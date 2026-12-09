"""Helpers for the /render_heatmap route: people-density heatmap over aptgan's walkable map.

Ported from heatmap/heatmap_playground.ipynb (heat_kernel, heat_grid, relative, render_guy).

render_heatmaps(model, n=None) -> render_heatmap once per trace file (fixed / unfixed)
    traces (door frame) -> each person's latest position -> heat_grid,
    masked to aptgan's walkable cells -> heatmaps/heatmap_<n>_<variant>.png + .npz
"""
import os
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import fftconvolve

import drawmap_supp

OUT_DIR = Path(os.environ.get("HUSHVIEW_OUT", Path(__file__).parent)) / "heatmaps"   # HUSHVIEW_OUT: smoke tests

# white (nobody) -> red (busiest). stops at a bright red so the top end never reads as black wall
HEAT_CMAP = LinearSegmentedColormap.from_list("heat", ["#ffffff", "#ffb3a7", "#ff4d3a", "#d10000"])

# render convention
RADIUS_M = 3.0
KERNEL = "gauss"


def kernel_reach(radius_m, kind):
    """how far (m) one person's heat spreads"""
    if not radius_m:
        return 0.0
    return radius_m if kind == "disk" else 1.5 * radius_m      # gauss: 3 sigma, sigma = radius_m / 2


def heat_kernel(radius_m, step, kind):
    """weights for spreading one person over their neighbourhood"""
    if kind == "disk":                       # count of people within radius_m
        n = int(np.ceil(radius_m / step))
        d = step * np.arange(-n, n + 1)
        return (d[None, :] ** 2 + d[:, None] ** 2 <= radius_m ** 2).astype(float)
    if kind == "gauss":                      # sigma = radius_m / 2, so ~95% of the weight is inside radius_m
        sigma = radius_m / 2
        n = int(np.ceil(3 * sigma / step))
        d = step * np.arange(-n, n + 1)
        r2 = d[None, :] ** 2 + d[:, None] ** 2
        return np.exp(-r2 / (2 * sigma ** 2)) * (r2 <= (3 * sigma) ** 2)   # cut at a circle, not a square
    raise ValueError(f"unknown kernel {kind!r}")


#dim1, dim2: the area we want OUT ((xl, yb), (xr, yt)). pos can be anywhere.
#radius_m:   neighbourhood size; 0 / None = raw per-cell counts
#kernel:     "disk"  -> each cell = number of people within radius_m (hard edge)
#            "gauss" -> same idea but nearer people count more (smooth)
def heat_grid(dim1, dim2, pos, step=0.1, radius_m=RADIUS_M, kernel=KERNEL):
    """heat per step x step cell over dim1..dim2. rows = y (bottom row first), cols = x.
       Spreads on a grid padded by the kernel's reach, THEN crops, so people just outside
       the area still warm its edge. People further out than the reach can't affect it."""
    (xl, yb), (xr, yt) = dim1, dim2
    pos = np.asarray(pos, dtype=float).reshape(-1, 2)
    nx = int(round((xr - xl) / step))
    ny = int(round((yt - yb) / step))
    p = int(np.ceil(kernel_reach(radius_m, kernel) / step))   # pad in whole cells -> crop lines up exactly

    xedges = xl + step * np.arange(-p, nx + p + 1)
    yedges = yb + step * np.arange(-p, ny + p + 1)
    counts, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=[xedges, yedges])  # drops anything past the pad
    counts = counts.T

    if p:
        counts = fftconvolve(counts, heat_kernel(radius_m, step, kernel), mode="same")
        counts[counts < 1e-9] = 0            # fft leaves tiny +-noise where there's nobody
    return counts[p:p + ny, p:p + nx]


def relative(grid):
    """busiest cell = 1.0 (NaNs ignored)"""
    peak = np.nanmax(grid) if np.isfinite(grid).any() else 0
    return grid / peak if peak > 0 else grid


#walk_img: 2D walkable image (0-1 float or 0-255 uint8), white = walkable.
#          row 0 is the BOTTOM of the space (same convention as rasterize.to_cells)
#origin:   door-frame metres of the bottom-left corner of pixel (0,0)
#res:      metres per pixel of walk_img (aptgan / rasterize.RES = 0.2)
def render_guy(pos, walk_img, origin, res, path, thresh=drawmap_supp.WALK_THRESH, step=0.1, radius_m=RADIUS_M, kernel=KERNEL,
               alpha=0.85, title=None):
    """Same as the notebook's render_guy, but saves the figure to `path` instead of showing it,
    and returns its diagnostics instead of printing them -> (grid, cell_walk, stats)."""
    import matplotlib
    matplotlib.use("Agg")   # no window: this runs inside the server
    import matplotlib.pyplot as plt

    #get render -> walkable mask
    img = np.asarray(walk_img, dtype=float)
    if img.max() > 1:
        img = img / 255.0
    walkable = img >= thresh
    H, W = img.shape
    xl, yb = origin
    xr, yt = xl + W * res, yb + H * res
    pos = np.asarray(pos, dtype=float).reshape(-1, 2)

    #get heatmap: built space-agnostic (padded), cropped to the render's footprint
    counts = heat_grid((xl, yb), (xr, yt), pos, step, radius_m, kernel)

    # resample the mask onto the heatmap grid: each heat cell takes the pixel its centre falls in
    ny, nx = counts.shape
    cy = yb + step * (np.arange(ny) + 0.5)
    cx = xl + step * (np.arange(nx) + 0.5)
    r = np.clip(np.floor((cy - yb) / res).astype(int), 0, H - 1)
    c = np.clip(np.floor((cx - xl) / res).astype(int), 0, W - 1)
    cell_walk = walkable[r[:, None], c[None, :]]

    # where are people relative to the render? (outside = bad crop/origin, on walls = drift/bad walls)
    stats = {"people": len(pos), "outside_frac": 0.0, "on_wall_frac": 0.0}
    if len(pos):
        raw = heat_grid((xl, yb), (xr, yt), pos, step, radius_m=0)
        n = len(pos)
        stats["outside_frac"] = float((n - raw.sum()) / n)
        stats["on_wall_frac"] = float(raw[~cell_walk].sum() / n)

    #create composite image: mask non-walkable, renormalise so max is over walkable cells only
    grid = relative(np.where(cell_walk, counts, np.nan))
    grid = np.where(grid > 0, grid, np.nan)   # empty walkable cells show the floor, not the cmap's 0

    fig, ax = plt.subplots(figsize=(8, 8 * (yt - yb) / (xr - xl)))
    ext = (xl, xr, yb, yt)
    ax.imshow(walkable, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    im = ax.imshow(grid, origin="lower", extent=ext, cmap=HEAT_CMAP, vmin=0, vmax=1,
                   alpha=alpha, interpolation="nearest")
    fig.colorbar(im, ax=ax, label="relative density (max = 1)")
    if xl <= 0 <= xr and yb <= 0 <= yt:
        ax.scatter([0], [0], marker="s", s=60, c="cyan", edgecolors="k", label="door")
        ax.legend(loc="upper right")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return grid, cell_walk, stats


def render_heatmaps(model, n: int | None = None, trim: bool = False, start: int = 0,
                    cutoff_s: float | None = None, t_s: float | None = None) -> dict:
    """render_heatmap for every trace file (fixed and unfixed) -> {variant: result}."""
    return {v: render_heatmap(model, n, trim, start, variant=v, cutoff_s=cutoff_s, t_s=t_s)
            for v in drawmap_supp.writetrace_supp.VARIANTS}


def positions_at(t_s: float, n: int, start: int, variant: str) -> tuple[np.ndarray, int]:
    """Where each walker in traces[start:n] is t_s seconds after their own walk started.

    Playback: every walk starts at t = 0 together. Walks that ended before t_s have left and aren't
    counted. The saved timeline includes the inserted rest pauses, so a resting walker sits still.
    Uses the whole walk (no cutoff/trim): those only change the map underneath.
    Returns (positions (k, 2) in the door frame, how many of them are resting).
    """
    traces = drawmap_supp.load_traces(n, start=start, variant=variant)
    with np.load(drawmap_supp.trace_path(variant)) as f:
        ts = [f[f"trace_{i}_t"] - f[f"trace_{i}_t"][0] for i in range(start, n)]
    pos, resting = [], 0
    for tr, t in zip(traces, ts):
        if t_s <= t[-1]:
            k = min(int(np.searchsorted(t, t_s)), len(t) - 1)
            pos.append(tr[k])
            resting += bool(k > 0 and np.array_equal(tr[k], tr[k - 1]))
    return np.array(pos, dtype=float).reshape(-1, 2), resting


def render_heatmap(model, n: int | None = None, trim: bool = False, start: int = 0, variant: str = "fixed",
                   cutoff_s: float | None = None, t_s: float | None = None) -> dict:
    """Heatmap of where the people in traces[start:n] are now (all traces by default),
    over the aptgan map for those same traces. start > 0 -> heatmap_<start>-<n>.*

    Each trace's last position counts as where that person is; with t_s, it's where they are t_s seconds
    into playback instead (positions_at: all walks start together, finished walks have left; files get
    a _t<seconds> tag). Runs draw_map first (one aptgan
    pass, so it's cheap) so the walkable map always matches the traces in traces_<variant>.npz.
    Writes heatmaps/heatmap_<n>_<variant>.png and .npz (grid, walkable, origin, step).
    """
    start, n = drawmap_supp.trace_range(n, start, variant)
    # trim=True: same consensus trimming as the map; a trimmed trace's "latest position" is its cut point
    # cutoff_s: a cut trace's "latest position" is where it was at the cutoff
    traces, trim_info = drawmap_supp.map_traces(n, trim, start, variant, cutoff_s)

    apt_path = drawmap_supp.OUT_DIR / drawmap_supp.draw_map(model, n, trim, start, variant, cutoff_s)["npz"]
    with np.load(apt_path) as a:
        prob, origin, res = a["prob"], a["origin"], float(a["res"])

    if t_s is None:
        pos, resting, who = np.array([tr[-1] for tr in traces]), None, "latest positions"
    else:
        pos, resting = positions_at(t_s, n, start, variant)
        who = f"t = {int(t_s // 60)}:{int(t_s % 60):02d}, {len(pos)} present, {resting} resting"

    OUT_DIR.mkdir(exist_ok=True)
    png_path = OUT_DIR / f"heatmap_{drawmap_supp.range_tag(start, n)}{'_trim' if trim else ''}{drawmap_supp.cutoff_tag(cutoff_s)}{'' if t_s is None else f'_t{t_s:g}'}_{variant}.png"
    npz_path = png_path.with_suffix(".npz")
    step = 0.1
    grid, cell_walk, stats = render_guy(pos, prob, origin, res, png_path, step=step,
                                        title=f"{variant}: {n - start} traces{f' ({start}-{n - 1})' if start else ''}{', trimmed' if trim else ''}{f', cut at {cutoff_s:g}s' if cutoff_s is not None else ''}, {who}")
    np.savez_compressed(npz_path, grid=grid, walkable=cell_walk, origin=origin, step=step, pos=pos)

    out = {"variant": variant, "n": n, "start": start, "cutoff_s": cutoff_s, "t_s": t_s, **stats, "aptgan": apt_path.name, "png": png_path.name, "npz": npz_path.name}
    if t_s is not None:
        out["resting"] = resting
    if trim_info is not None:
        out["trim"] = trim_info
    return out
