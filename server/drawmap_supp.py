"""Helpers for the /draw_map route: run aptgan over the traces saved by /write_trace.

draw_map(model, n=None)
    traces.npz (first n traces, or all) -> rasterize_x -> aptgan -> aptgans/aptgan_<n>.npz + .png
"""
from pathlib import Path

import numpy as np
import torch

import writetrace_supp
from rasterize import RES, rasterize_x

OUT_DIR = Path(__file__).parent / "aptgans"
MARGIN = 2.5   # meters of empty canvas around the traces (same as the training loss-mask radius)
HZ = 10        # traces.npz positions are 10 Hz
ALIGN_START = 1.0  # m of path: skip the first step or so, where RoNIN's heading is still swinging
ALIGN_END = 5.5    # m of path: end of the straight walk-in (one parking-spot length on the yellow line)
CONTEXT_PAD = 48   # px (9.6 m) of empty canvas added on every side before aptgan
KEEP_PAD = 16      # px (3.2 m) of that padding kept in the output, so the map's outer boundary shows
MIN_SIDE = 256     # px; aptgan trained on 256x256 crops, so give it at least that much canvas
WALK_THRESH = 0.6  # prob at or above this counts as walkable in the binary render panel


def to_door_frame(pos: np.ndarray, start: float = ALIGN_START, end: float = ALIGN_END) -> np.ndarray:
    """Put one trace in aptgan's door frame: start at (0, 0), the straight walk-in along +y.

    Assumes every recording starts at the same door and walks straight in (the yellow line) for
    its first ~5.5 m. RoNIN's x/y heading is arbitrary per recording, so this rotation is what
    makes traces from different recordings line up.

    The heading is a line fit (principal direction) over the points between `start` and `end`
    metres of path walked. Using a single point ~2 m in was unreliable: RoNIN's heading swings
    20-60 deg over the first few seconds, so one point picked up a large, mostly one-sided error.
    """
    p = pos - pos[0]
    walked = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    seg = p[(walked >= start) & (walked <= end)]
    if len(seg) >= 5:
        _, _, vt = np.linalg.svd(seg - seg.mean(axis=0), full_matrices=False)
        hx, hy = vt[0]
        if np.dot(vt[0], seg[-1] - seg[0]) < 0:   # svd's sign is arbitrary: point it along the walk
            hx, hy = -hx, -hy
    else:
        # too short to fit a line: fall back to the direction of the last point reached
        far = np.nonzero(walked > 0)[0]
        if len(far) == 0:
            return p   # never moved: no heading to align on
        hx, hy = p[far[-1]]
    a = np.arctan2(hx, hy)                 # rotate the heading (hx, hy) onto +y
    rot = np.array([[np.cos(a), -np.sin(a)],
                    [np.sin(a),  np.cos(a)]])
    return p @ rot.T


def load_traces(n: int | None = None) -> list[np.ndarray]:
    """(T, 2) position arrays from traces.npz in the order they were written, in the door frame;
    the first n if given."""
    path = writetrace_supp.TRACES_PATH
    if not path.exists():
        raise ValueError(f"no traces saved yet ({path.name} does not exist)")
    with np.load(path) as f:
        count = sum(k.endswith("_pos") for k in f.files)
        if n is None:
            n = count
        if not 1 <= n <= count:
            raise ValueError(f"n must be between 1 and {count} (traces saved), got {n}")
        return [to_door_frame(f[f"trace_{i}_pos"].astype(np.float64)) for i in range(n)]


def canvas_for(traces: list[np.ndarray], res: float = RES, margin: float = MARGIN):
    """origin (x, y) in meters and (H, W) in pixels covering every trace plus a margin,
    with H and W rounded up to a multiple of 4 (what the generator's 2 downsamples need)."""
    pts = np.concatenate(traces)
    lo = pts.min(axis=0) - margin
    hi = pts.max(axis=0) + margin
    W, H = np.ceil((hi - lo) / res).astype(int)
    H, W = H + (-H) % 4, W + (-W) % 4
    return lo, (int(H), int(W))


def pad_canvas(X: np.ndarray, pad: int = CONTEXT_PAD, keep: int = KEEP_PAD, min_side: int = MIN_SIDE,
               multiple: int = 4) -> tuple[np.ndarray, tuple[slice, slice]]:
    """Zero-pad a (C, H, W) rasterized input on all 4 edges before it goes into aptgan.

    Each side gets at least `pad` px, and each dimension grows to at least `min_side` (centred),
    rounded up to `multiple`. Zeros are "nobody walked here" in every channel, the same as the
    zero-filled edges of the training crops. Without this the traces run right to the canvas
    border, where aptgan's reflect-padded convs mirror them back in and the instance norm sees a
    much smaller, busier canvas than it trained on -> streaks and blobs along the edges.

    aptgan's walkable area spills ~3 m past the trace canvas, so the crop keeps `keep` px of the
    padding on every side (shift the origin by -keep px to match). It stays well clear of the
    outermost rows, where the generator still leaves a band of horizontal streaks.

    Returns (X_padded, (rows, cols)); `out[..., rows, cols]` is X's canvas plus `keep` px per side.
    """
    assert keep <= pad, "can't keep more padding than was added"
    _, H, W = X.shape

    def split(n):
        total = max(n + 2 * pad, min_side)
        total += (-total) % multiple
        before = (total - n) // 2
        return before, total - n - before

    (top, bottom), (left, right) = split(H), split(W)
    Xp = np.pad(X, ((0, 0), (top, bottom), (left, right)))
    return Xp, (slice(top - keep, top + H + keep), slice(left - keep, left + W + keep))


@torch.no_grad()
def draw_map(model: torch.nn.Module, n: int | None = None) -> dict:
    """Run aptgan over the first n saved traces (all of them when n is None).

    Writes aptgans/aptgan_<n>.npz with
        prob    (H, W) walkable probability, row 0 = lowest y
        X       (5, H, W) the rasterized model input
        origin  (2,) world (x, y) in meters of pixel (0, 0)'s corner
        res     meters per pixel
    and aptgans/aptgan_<n>.png (traffic | walkable probability | walkable >= WALK_THRESH) for a quick look.
    """
    traces = load_traces(n)
    n = len(traces)
    origin, shape = canvas_for(traces)

    X = rasterize_x(traces, origin, shape, hz=HZ)
    # pad -> aptgan -> crop back to the canvas plus KEEP_PAD px per side
    Xp, crop = pad_canvas(X)
    prob = torch.sigmoid(model(torch.from_numpy(Xp)[None]))[0, 0].numpy()[crop]
    X = Xp[(slice(None), *crop)]            # keep the saved/rendered input on the same canvas
    origin = origin - KEEP_PAD * RES
    shape = prob.shape

    OUT_DIR.mkdir(exist_ok=True)
    npz_path = OUT_DIR / f"aptgan_{n}.npz"
    png_path = npz_path.with_suffix(".png")
    np.savez_compressed(npz_path, prob=prob, X=X, origin=origin, res=RES)
    _render(X, prob, traces, origin, png_path)

    return {"n": n, "shape": list(shape), "origin": origin.tolist(), "res": RES,
            "npz": npz_path.name, "png": png_path.name}


def _render(X: np.ndarray, prob: np.ndarray, traces: list[np.ndarray], origin: np.ndarray, path: Path):
    import matplotlib
    matplotlib.use("Agg")   # no window: this runs inside the server
    import matplotlib.pyplot as plt

    n = len(traces)
    H, W = prob.shape
    # plot in metres so the trace lines and the rasters share coordinates
    ext = (origin[0], origin[0] + W * RES, origin[1], origin[1] + H * RES)
    fig, axs = plt.subplots(1, 3, figsize=(3 * max(4, 6 * W / max(H, W)), max(4, 6 * H / max(H, W))))

    axs[0].imshow(X[0], origin="lower", extent=ext, interpolation="nearest", cmap="gray_r", alpha=0.5)
    colors = plt.get_cmap("tab10").colors
    for i, tr in enumerate(traces):
        c = colors[i % len(colors)]
        axs[0].plot(tr[:, 0], tr[:, 1], color=c, lw=1.5, label=f"trace {i} ({len(tr) / HZ:.0f}s)")
        axs[0].scatter(*tr[-1], color=c, s=25, edgecolors="k", zorder=3)   # end point
    axs[0].scatter([0], [0], marker="s", s=50, c="cyan", edgecolors="k", zorder=4, label="door")
    axs[0].set_title(f"traffic ({n} traces)")

    axs[1].imshow(prob, origin="lower", extent=ext, interpolation="nearest", cmap="gray", vmin=0, vmax=1)
    axs[1].set_title("aptgan walkable prob")

    axs[2].imshow(prob >= WALK_THRESH, origin="lower", extent=ext, interpolation="nearest",
                  cmap="gray", vmin=0, vmax=1)
    axs[2].set_title(f"walkable (prob >= {WALK_THRESH})")
    for ax in axs:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
