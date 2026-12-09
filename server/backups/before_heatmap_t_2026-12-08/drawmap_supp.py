"""Helpers for the /draw_map route: run aptgan over the traces saved by /write_trace.

draw_maps(model, n=None, trim=False, start=0)
    runs draw_map once per trace file, same render pipeline for both:
      traces_fixed.npz   (compass alignment)  -> aptgans/aptgan_<n>_fixed.npz + .png
      traces_unfixed.npz (line fit only)      -> aptgans/aptgan_<n>_unfixed.npz + .png
    traces start..n-1, like python's [start:n]; all of them by default (aptgan_<start>-<n>_* when start > 0)
"""
import os
from pathlib import Path

import numpy as np
import torch

import writetrace_supp
from trim_drift import trim_traces
from rasterize import RES, rasterize_x

OUT_DIR = Path(os.environ.get("HUSHVIEW_OUT", Path(__file__).parent)) / "aptgans"   # HUSHVIEW_OUT: smoke tests
MARGIN = 2.5   # meters of empty canvas around the traces (same as the training loss-mask radius)
HZ = 10        # saved trace positions are 10 Hz
ALIGN_START = 1.0  # m of path: skip the first step or so, where RoNIN's heading is still swinging
ALIGN_END = 5.5    # m of path: end of the straight walk-in (one parking-spot length on the yellow line)
CONTEXT_PAD = 48   # px (9.6 m) of empty canvas added on every side before aptgan
KEEP_PAD = 16      # px (3.2 m) of that padding kept in the output, so the map's outer boundary shows
MIN_SIDE = 256     # px; aptgan trained on 256x256 crops, so give it at least that much canvas
WALK_THRESH = 0.6  # prob at or above this counts as walkable in the binary render panel
# Weight of the compass vs the door line fit for each trace's walk-in heading (see walkin_headings).
# 1.0 = compass only where a trace has one; the line fits still set the shared door direction.
# Picked on the 9 walks of 2026-12-05 (kalaman/): share of walked metres within 2 m of another walk was
# 0.638 line fit only, 0.614 at 0.5, 0.681 compass only (leave-one-walk-out: 0.604 / 0.579 / 0.642).
W_COMPASS = 1.0
MIN_COMPASS_TRACES = 3  # need this many compass traces to calibrate the door's compass bearing


def line_heading(pos: np.ndarray, start: float = ALIGN_START, end: float = ALIGN_END) -> float | None:
    """Direction (rad, RoNIN frame) of the straight walk-in, from a line fit (principal direction)
    over the points between `start` and `end` metres of path walked.

    Assumes every recording starts at the same door and walks straight in (the yellow line) for
    its first ~5.5 m. Using a single point ~2 m in was unreliable: RoNIN's heading swings
    20-60 deg over the first few seconds, so one point picked up a large, mostly one-sided error.
    Too short to fit: the direction of the last point reached; never moved: None.
    """
    p = pos - pos[0]
    walked = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    seg = p[(walked >= start) & (walked <= end)]
    if len(seg) >= 5:
        _, _, vt = np.linalg.svd(seg - seg.mean(axis=0), full_matrices=False)
        h = vt[0]
        if np.dot(h, seg[-1] - seg[0]) < 0:   # svd's sign is arbitrary: point it along the walk
            h = -h
    else:
        far = np.nonzero(walked > 0)[0]
        if len(far) == 0:
            return None
        h = p[far[-1]]
    return float(np.arctan2(h[1], h[0]))


def to_door_frame(pos: np.ndarray, heading: float | None = None) -> np.ndarray:
    """Put one trace in aptgan's door frame: start at (0, 0), the walk-in direction along +y.

    RoNIN's x/y heading is arbitrary per recording, so this rotation is what makes traces from
    different recordings line up. `heading` is the walk-in direction in the trace's RoNIN frame
    (rad); None means use the door line fit alone (line_heading).
    """
    p = pos - pos[0]
    if heading is None:
        heading = line_heading(pos)
        if heading is None:
            return p   # never moved: no heading to align on
    a = np.pi / 2 - heading                # rotate the heading onto +y
    rot = np.array([[np.cos(a), -np.sin(a)],
                    [np.sin(a),  np.cos(a)]])
    return p @ rot.T


def walkin_headings(pos_list: list[np.ndarray], norths: list[float | None],
                    w_compass: float = W_COMPASS, min_compass: int = MIN_COMPASS_TRACES) -> tuple[list, dict]:
    """Walk-in heading per trace (rad, its own RoNIN frame), combining the line fit with the compass.

    The compass gives north's angle in each trace's frame. The walk-in's compass bearing is the same
    for every trace (same door, same yellow line), so it is calibrated from the data:
        bearing = circular mean over compass traces of (north - line_heading)
        compass walk-in heading = north - bearing
    and the two estimates of the same angle are blended by w_compass (circular weighted mean).
    Traces without a compass angle, or sets with fewer than min_compass of them, use the line fit.
    Returns (headings, info).
    """
    line = [line_heading(p) for p in pos_list]
    have = [i for i, (h, nb) in enumerate(zip(line, norths)) if h is not None and nb is not None]
    info = {"compass_traces": len(have), "w_compass": w_compass}
    if len(have) < min_compass or w_compass <= 0:
        info["used_compass"] = False
        return line, info
    diff = np.array([norths[i] - line[i] for i in have])
    bearing = float(np.angle(np.mean(np.exp(1j * diff))))
    out = list(line)
    for i in have:
        comp = norths[i] - bearing
        out[i] = float(np.angle((1 - w_compass) * np.exp(1j * line[i]) + w_compass * np.exp(1j * comp)))
    resid = np.degrees(np.angle(np.exp(1j * (diff - bearing))))
    info.update(used_compass=True, walkin_offset_deg=round(float(np.degrees(bearing)), 1),
                line_vs_compass_sd_deg=round(float(np.sqrt(np.mean(resid ** 2))), 1))
    return out, info


def trace_path(variant: str) -> Path:
    if variant not in writetrace_supp.TRACE_FILES:
        raise ValueError(f"variant must be one of {writetrace_supp.VARIANTS}, got {variant!r}")
    return writetrace_supp.TRACE_FILES[variant]


def trace_range(n: int | None = None, start: int = 0, variant: str = "fixed") -> tuple[int, int]:
    """Resolve the trace indices [start, n) to use, like python's traces[start:n].
    n=None means up to the last saved trace. Raises ValueError for an empty/out-of-range selection."""
    path = trace_path(variant)
    if not path.exists():
        raise ValueError(f"no traces saved yet ({path.name} does not exist)")
    with np.load(path) as f:
        count = sum(k.endswith("_pos") for k in f.files)
    if n is None:
        n = count
    if not 1 <= n <= count:
        raise ValueError(f"n must be between 1 and {count} (traces saved), got {n}")
    if not 0 <= start < n:
        raise ValueError(f"start must be between 0 and n - 1 = {n - 1}, got {start}")
    return start, n


def range_tag(start: int, n: int) -> str:
    """file-name tag for a selection: '<n>' from the first trace (as before), '<start>-<n>' otherwise"""
    return f"{n}" if start == 0 else f"{start}-{n}"


def load_traces(n: int | None = None, with_info: bool = False, start: int = 0, variant: str = "fixed"):
    """(T, 2) position arrays from traces_<variant>.npz in the order they were written, in the door frame;
    traces[start:n] (all of them by default). Traces saved with a compass angle (trace_<i>_north)
    are aligned with the line fit + compass blend (walkin_headings); older ones with the line fit
    alone. The compass calibration only sees the selected traces.
    with_info=True also returns the alignment summary."""
    start, n = trace_range(n, start, variant)
    with np.load(trace_path(variant)) as f:
        idx = range(start, n)
        pos = [f[f"trace_{i}_pos"].astype(np.float64) for i in idx]
        norths = [float(f[f"trace_{i}_north"]) if f"trace_{i}_north" in f.files else None for i in idx]
    heads, info = walkin_headings(pos, norths)
    traces = [to_door_frame(p, h) for p, h in zip(pos, heads)]
    return (traces, info) if with_info else traces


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


def cut_trace(pos: np.ndarray, cutoff_s: float, hz: float = HZ) -> np.ndarray:
    """Keep a door-frame trace only up to `cutoff_s` seconds of *recorded* walking time.

    Crude backoff: RoNIN's error compounds with time, so late samples are the least trustworthy.
    The inserted rest pauses (writetrace_supp.insert_pauses: exactly repeated positions) don't
    count toward the clock, since no RoNIN error builds up during them; real recorded time does,
    including time actually stood still (RoNIN never returns exactly the same position twice).
    Pauses that start before the cutoff are kept whole, so the heatmap dwell is unchanged.
    """
    recorded = np.r_[False, np.any(np.diff(pos, axis=0) != 0, axis=1)]   # sample came from RoNIN
    elapsed = np.cumsum(recorded) / hz
    return pos[elapsed <= cutoff_s]


def cutoff_tag(cutoff_s: float | None) -> str:
    return "" if cutoff_s is None else f"_c{cutoff_s:g}"


def map_traces(n: int | None = None, trim: bool = False, start: int = 0,
               variant: str = "fixed", cutoff_s: float | None = None) -> tuple[list[np.ndarray], dict | None]:
    """The door-frame traces[start:n] that go into the map, plus a trim summary when trim=True
    (freak-drift tails cut / traces dropped against the consensus, see trim_drift.py).
    Trim indices are positions within the selection (add start for the trace-file index)."""
    traces = load_traces(n, start=start, variant=variant)
    if cutoff_s is not None:
        # after alignment (which needs the first ~5.5 m), before trimming
        if cutoff_s <= 0:
            raise ValueError(f"cutoff must be > 0 seconds, got {cutoff_s:g}")
        traces = [cut_trace(tr, cutoff_s) for tr in traces]
    if not trim:
        return traces, None
    kept, report = trim_traces(traces)
    total = sum(r["total_m"] for r in report)
    summary = {
        "dropped": [r["index"] for r in report if r["status"] == "dropped"],
        "trimmed": [r["index"] for r in report if r["status"] == "trimmed"],
        "path_kept_frac": round(sum(r["kept_m"] for r in report) / total, 3) if total else 0.0,
    }
    if not kept:
        raise ValueError("trimming dropped every trace")
    return kept, summary


@torch.no_grad()
def draw_maps(model: torch.nn.Module, n: int | None = None, trim: bool = False, start: int = 0,
              cutoff_s: float | None = None) -> dict:
    """draw_map for every trace file (fixed and unfixed) over the same selection -> {variant: result}."""
    return {v: draw_map(model, n, trim, start, variant=v, cutoff_s=cutoff_s) for v in writetrace_supp.VARIANTS}


@torch.no_grad()
def draw_map(model: torch.nn.Module, n: int | None = None, trim: bool = False, start: int = 0,
             variant: str = "fixed", cutoff_s: float | None = None) -> dict:
    """Run aptgan over traces[start:n] of traces_<variant>.npz (all of them by default).
    With start > 0 the files are aptgan_<start>-<n>_<variant>.* instead of aptgan_<n>_<variant>.*

    Writes aptgans/aptgan_<n>_<variant>.npz with
        prob    (H, W) walkable probability, row 0 = lowest y
        X       (5, H, W) the rasterized model input
        origin  (2,) world (x, y) in meters of pixel (0, 0)'s corner
        res     meters per pixel
    and aptgans/aptgan_<n>_<variant>.png (traffic | walkable probability | walkable >= WALK_THRESH).
    With trim=True, freak drift is trimmed first and the files are aptgan_<n>_trim_<variant>.*
    With cutoff_s, every trace is cut after that many seconds of recorded walking (cut_trace) and the
    files are aptgan_<n>_c<cutoff>_<variant>.*
    (n still counts the traces before trimming).
    """
    start, n = trace_range(n, start, variant)
    traces, trim_info = map_traces(n, trim, start, variant, cutoff_s)
    origin, shape = canvas_for(traces)

    X = rasterize_x(traces, origin, shape, hz=HZ)
    # pad -> aptgan -> crop back to the canvas plus KEEP_PAD px per side
    Xp, crop = pad_canvas(X)
    prob = torch.sigmoid(model(torch.from_numpy(Xp)[None]))[0, 0].numpy()[crop]
    X = Xp[(slice(None), *crop)]            # keep the saved/rendered input on the same canvas
    origin = origin - KEEP_PAD * RES
    shape = prob.shape

    OUT_DIR.mkdir(exist_ok=True)
    npz_path = OUT_DIR / f"aptgan_{range_tag(start, n)}{'_trim' if trim else ''}{cutoff_tag(cutoff_s)}_{variant}.npz"
    png_path = npz_path.with_suffix(".png")
    np.savez_compressed(npz_path, prob=prob, X=X, origin=origin, res=RES)
    _render(X, prob, traces, origin, png_path, trimmed=trim, first=start, variant=variant, cutoff_s=cutoff_s)

    out = {"variant": variant, "n": n, "start": start, "cutoff_s": cutoff_s, "shape": list(shape), "origin": origin.tolist(), "res": RES,
           "npz": npz_path.name, "png": png_path.name}
    if trim_info is not None:
        out["trim"] = trim_info
    return out


def _render(X: np.ndarray, prob: np.ndarray, traces: list[np.ndarray], origin: np.ndarray, path: Path,
            trimmed: bool = False, first: int = 0, variant: str = "", cutoff_s: float | None = None):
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
    which = f"traces {first}-{first + n - 1}" if first else f"{n} traces"
    cut = f", cut at {cutoff_s:g}s" if cutoff_s is not None else ""
    axs[0].set_title(f"traffic ({which}{', trimmed' if trimmed else ''}{cut})")
    if variant:
        label = {"fixed": "fixed: compass heading alignment", "unfixed": "unfixed: door line fit only"}
        fig.suptitle(label.get(variant, variant), y=1.04, fontsize=14, fontweight="bold")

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
