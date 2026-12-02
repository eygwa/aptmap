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
ALIGN_DIST = 2.0   # meters of walking used to measure each trace's initial heading


def to_door_frame(pos: np.ndarray, dist: float = ALIGN_DIST) -> np.ndarray:
    """Put one trace in aptgan's door frame: start at (0, 0), first steps along +y (into the building).

    Assumes every recording starts at the same door and walks straight in for its first few
    steps. RoNIN's x/y heading is arbitrary per recording, so this rotation is what makes
    traces from different recordings line up.
    """
    p = pos - pos[0]
    far = np.nonzero(np.hypot(p[:, 0], p[:, 1]) >= dist)[0]
    if len(far) == 0:
        return p   # never got `dist` away from the start: no heading to align on
    hx, hy = p[far[0]]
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


@torch.no_grad()
def draw_map(model: torch.nn.Module, n: int | None = None) -> dict:
    """Run aptgan over the first n saved traces (all of them when n is None).

    Writes aptgans/aptgan_<n>.npz with
        prob    (H, W) walkable probability, row 0 = lowest y
        X       (5, H, W) the rasterized model input
        origin  (2,) world (x, y) in meters of pixel (0, 0)'s corner
        res     meters per pixel
    and aptgans/aptgan_<n>.png (traffic | walkable probability) for a quick look.
    """
    traces = load_traces(n)
    n = len(traces)
    origin, shape = canvas_for(traces)

    X = rasterize_x(traces, origin, shape, hz=HZ)
    prob = torch.sigmoid(model(torch.from_numpy(X)[None]))[0, 0].numpy()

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
    fig, axs = plt.subplots(1, 2, figsize=(2 * max(4, 6 * W / max(H, W)), max(4, 6 * H / max(H, W))))

    axs[0].imshow(X[0], origin="lower", extent=ext, interpolation="nearest", cmap="gray_r", alpha=0.5)
    colors = plt.get_cmap("tab10").colors
    for i, tr in enumerate(traces):
        c = colors[i % len(colors)]
        axs[0].plot(tr[:, 0], tr[:, 1], color=c, lw=1.5, label=f"trace {i} ({len(tr) / HZ:.0f}s)")
        axs[0].scatter(*tr[-1], color=c, s=25, edgecolors="k", zorder=3)   # end point
    axs[0].scatter([0], [0], marker="s", s=50, c="cyan", edgecolors="k", zorder=4, label="door")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[0].set_title(f"traffic ({n} traces)")

    axs[1].imshow(prob, origin="lower", extent=ext, interpolation="nearest", cmap="gray", vmin=0, vmax=1)
    axs[1].set_title("aptgan walkable prob")
    for ax in axs:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
