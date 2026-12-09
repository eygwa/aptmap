"""Mass renders of the real-walk results for slides and GIFs -> docs/figures/ (run from server/).

    python3 render_figures.py [--max-n 50] [--only map_traces,heatmap_traces,...]

Every frame in a set uses the same axes extent and size, so a folder of frames turns straight into
a GIF (e.g. `convert -delay 25 map_traces/grid/*.png map_traces.gif`). Reads traces_fixed.npz /
traces_unfixed.npz read-only and runs the same aptgan pass as /draw_map (pad -> aptgan -> crop).

Sets:
  map_traces/      n = 1..max_n; walkable probability (not thresholded) with the walks drawn on top.
                   grid/ = 2x2 (fixed | unfixed) x (no cutoff | 80 s cutoff); single panels in the
                   other subfolders. probs.npz holds every map.
  heatmap_time/    the app over time: all walks start together at t = 0, and every --heat-step seconds
                   each walker still recording is placed at their position at that time (rest pauses
                   included, so walkers sit still while resting; finished walks have left). Density is
                   drawn over the aptgan map of ALL saved walks cut at prob >= 0.6, on one fixed colour
                   scale across frames (people nearby, not renormalised per frame). Never cut.
  thresholds/      n = max_n; walkable cut at 0.1 ... 0.9; 2x2 like map_traces.
  time_lapse/      n = max_n; cutoff 10 s ... 180 s: the map as walking time (and drift) builds up.
  single_walks/    each walk alone, compass-aligned (fixed) vs line-fit (unfixed).
  walks.csv        one row per walk: duration, distance, compass angle, line fit vs compass.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import drawmap_supp as d
import heatmap_supp as h
from models import Generator
from rasterize import RES, rasterize_x

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
VARIANTS = ("fixed", "unfixed")
LABEL = {"fixed": "fixed (compass)", "unfixed": "unfixed (line fit)"}
CUT = 80
HEAT_VMAX = 4.0   # heatmap_time colour scale: >= 4 people nearby is the darkest red
COLORS = plt.get_cmap("tab20").colors


def load_model():
    g = Generator(in_ch=5, out_ch=1, ch=64, n_blocks=6)
    g.load_state_dict(torch.load(Path(__file__).parent / "aptgan_best.pt", map_location="cpu", weights_only=False)["G"])
    return g.eval()


@torch.no_grad()
def run_aptgan(model, traces):
    """same pass as drawmap_supp.draw_map -> (prob, origin)"""
    origin, shape = d.canvas_for(traces)
    X = rasterize_x(traces, origin, shape, hz=d.HZ)
    Xp, crop = d.pad_canvas(X)
    prob = torch.sigmoid(model(torch.from_numpy(Xp)[None]))[0, 0].numpy()[crop]
    return prob, origin - d.KEEP_PAD * RES


def ext_of(prob, origin):
    H, W = prob.shape
    return (origin[0], origin[0] + W * RES, origin[1], origin[1] + H * RES)


def style(ax, lim, title):
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal")
    ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11)


def draw_prob(ax, prob, origin, traces, lim, title, thresh=None):
    img = prob if thresh is None else (prob >= thresh)
    ax.imshow(img, origin="lower", extent=ext_of(prob, origin), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for i, tr in enumerate(traces):
        ax.plot(tr[:, 0], tr[:, 1], color=COLORS[i % 20], lw=0.6, alpha=0.8)
    ax.scatter([0], [0], marker="s", s=30, c="cyan", edgecolors="k", zorder=5)
    style(ax, lim, title)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, facecolor="white")
    plt.close(fig)


def all_traces(max_n):
    return {v: d.load_traces(max_n, variant=v) for v in VARIANTS}


def limits(traces_by_v, pad=6.0):
    pts = np.concatenate([np.concatenate(t) for t in traces_by_v.values()])
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    return (lo[0], hi[0], lo[1], hi[1])


def map_traces(model, T, lim, max_n):
    out = OUT / "map_traces"
    store = {}
    for n in range(1, max_n + 1):
        fig, axs = plt.subplots(2, 2, figsize=(12, 12 * (lim[3] - lim[2]) / (lim[1] - lim[0]) + 1))
        for r, v in enumerate(VARIANTS):
            for c, cut in enumerate((None, CUT)):
                trs = T[v][:n] if cut is None else [d.cut_trace(t, cut) for t in T[v][:n]]
                prob, origin = run_aptgan(model, trs)
                store[f"{v}_{'c80' if cut else 'full'}_{n:02d}_prob"] = prob.astype(np.float16)
                store[f"{v}_{'c80' if cut else 'full'}_{n:02d}_origin"] = origin
                t = f"{LABEL[v]}, {'no cutoff' if cut is None else f'cut at {CUT} s'}"
                draw_prob(axs[r, c], prob, origin, trs, lim, t)
                f1, a1 = plt.subplots(figsize=(6, 6 * (lim[3] - lim[2]) / (lim[1] - lim[0]) + 0.5))
                draw_prob(a1, prob, origin, trs, lim, f"{t}: n = {n}")
                save(f1, out / f"{v}_{'c80' if cut else 'full'}" / f"n{n:02d}.png")
        fig.suptitle(f"aptgan walkable probability, first {n} walk{'s' * (n > 1)}", fontsize=15, fontweight="bold")
        fig.tight_layout()
        save(fig, out / "grid" / f"n{n:02d}.png")
        print("map_traces", n, flush=True)
    np.savez_compressed(out / "probs.npz", **store)
    return store


def heat_panel(ax, prob, origin, pos, lim, title, vmax=None, return_grid=False):
    walk = prob >= d.WALK_THRESH
    step = 0.2
    nx, ny = int((lim[1] - lim[0]) / step), int((lim[3] - lim[2]) / step)
    xr, yt = lim[0] + nx * step, lim[2] + ny * step
    counts = h.heat_grid((lim[0], lim[2]), (xr, yt), pos, step)
    cy = lim[2] + step * (np.arange(ny) + 0.5); cx = lim[0] + step * (np.arange(nx) + 0.5)
    H, W = prob.shape
    r = np.floor((cy - origin[1]) / RES).astype(int); c = np.floor((cx - origin[0]) / RES).astype(int)
    ok = (r[:, None] >= 0) & (r[:, None] < H) & (c[None, :] >= 0) & (c[None, :] < W)
    cell_walk = np.zeros((ny, nx), bool)
    cell_walk[ok] = walk[np.clip(r, 0, H - 1)[:, None].repeat(nx, 1)[ok], np.clip(c, 0, W - 1)[None, :].repeat(ny, 0)[ok]]
    masked = np.where(cell_walk, counts, np.nan)
    if return_grid:
        return masked
    grid = h.relative(masked) if vmax is None else masked
    grid = np.where(grid > 1e-3, grid, np.nan)
    e = (lim[0], xr, lim[2], yt)
    ax.imshow(cell_walk, origin="lower", extent=e, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    im = ax.imshow(grid, origin="lower", extent=e, cmap=h.HEAT_CMAP, vmin=0, vmax=1 if vmax is None else vmax,
                   alpha=0.85, interpolation="nearest")
    if len(pos):
        ax.scatter(*np.asarray(pos).T, s=8, c="k", marker="x", lw=0.6, zorder=4)
    ax.scatter([0], [0], marker="s", s=30, c="cyan", edgecolors="k", zorder=5)
    style(ax, lim, title)
    return im


def heatmap_time(model, step=10):
    """All saved walks played back together from t = 0 (see the module docstring)."""
    out = OUT / "heatmap_time"
    with np.load(d.trace_path("fixed")) as f:
        count = sum(k.endswith("_pos") for k in f.files)
        ts = [f[f"trace_{i}_t"] - f[f"trace_{i}_t"][0] for i in range(count)]
    T = {v: d.load_traces(count, variant=v) for v in VARIANTS}           # door frame, same sample order as ts
    lim = limits(T)
    maps = {v: run_aptgan(model, T[v]) for v in VARIANTS}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "maps.npz",
                        **{f"{v}_prob": maps[v][0] for v in VARIANTS}, **{f"{v}_origin": maps[v][1] for v in VARIANTS})
    times = np.arange(0, max(t[-1] for t in ts) + step, step)

    def at(v, tt):
        """(positions, how many of them are resting) of the walkers still recording at time tt"""
        pos, resting = [], 0
        for tr, t in zip(T[v], ts):
            if tt <= t[-1]:
                k = min(np.searchsorted(t, tt), len(t) - 1)
                pos.append(tr[k])
                resting += k > 0 and np.array_equal(tr[k], tr[k - 1])
        return np.array(pos).reshape(-1, 2), resting

    # one fixed colour scale for every frame, in "people nearby" (each person adds 1 at their own spot,
    # fading over ~3 m). Capped at HEAT_VMAX so the crowd at the door at t = 0 doesn't wash out the rest.
    vmax = HEAT_VMAX

    aspect = (lim[3] - lim[2]) / (lim[1] - lim[0])
    for k, tt in enumerate(times):
        clock = f"{int(tt // 60)}:{int(tt % 60):02d}"
        fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.5 * aspect + 0.9), layout="constrained")
        for ax, v in zip(axs, VARIANTS):
            pos, resting = at(v, tt)
            im = heat_panel(ax, *maps[v], pos, lim, f"{LABEL[v]}: {len(pos)} people, {resting} resting", vmax=vmax)
            f1, a1 = plt.subplots(figsize=(7.5, 6.5 * aspect + 0.5), layout="constrained")
            im1 = heat_panel(a1, *maps[v], pos, lim, f"{LABEL[v]}, t = {clock}: {len(pos)} people, {resting} resting", vmax=vmax)
            f1.colorbar(im1, ax=a1, shrink=0.8, label=f"people nearby (capped at {HEAT_VMAX:g})")
            save(f1, out / v / f"t{k:03d}.png")
        fig.colorbar(im, ax=axs, shrink=0.8, label=f"people nearby (capped at {HEAT_VMAX:g})")
        fig.suptitle(f"t = {clock}: all {count} walks played back together (map: aptgan on all {count}, prob >= 0.6)",
                     fontsize=13, fontweight="bold")
        save(fig, out / "pair" / f"t{k:03d}.png")
    print("heatmap_time", len(times), "frames", flush=True)


def heatmap_traces(model, T, lim, max_n, store, every=5):
    out = OUT / "heatmap_traces"
    for n in range(every, max_n + 1, every):
        fig, axs = plt.subplots(1, 2, figsize=(13, 6.5 * (lim[3] - lim[2]) / (lim[1] - lim[0]) + 0.8))
        for ax, v in zip(axs, VARIANTS):
            key = f"{v}_full_{n:02d}"
            if store and key + "_prob" in store:
                prob, origin = store[key + "_prob"].astype(np.float32), store[key + "_origin"]
            else:
                prob, origin = run_aptgan(model, T[v][:n])
            pos = np.array([t[-1] for t in T[v][:n]])
            heat_panel(ax, prob, origin, pos, lim, LABEL[v])
            f1, a1 = plt.subplots(figsize=(6.5, 6.5 * (lim[3] - lim[2]) / (lim[1] - lim[0]) + 0.5))
            heat_panel(a1, prob, origin, pos, lim, f"{LABEL[v]}: {n} walkers")
            save(f1, out / v / f"n{n:02d}.png")
        fig.suptitle(f"where the first {n} walkers ended up (latest position, 3 m gauss, no cutoff)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        save(fig, out / "pair" / f"n{n:02d}.png")
        print("heatmap", n, flush=True)


def thresholds(model, T, lim, max_n, store):
    out = OUT / "thresholds"
    maps = {}
    for v in VARIANTS:
        for cut in (None, CUT):
            key = f"{v}_{'c80' if cut else 'full'}_{max_n:02d}"
            trs = T[v][:max_n] if cut is None else [d.cut_trace(t, cut) for t in T[v][:max_n]]
            if store and key + "_prob" in store:
                maps[(v, cut)] = (store[key + "_prob"].astype(np.float32), store[key + "_origin"], trs)
            else:
                maps[(v, cut)] = (*run_aptgan(model, trs), trs)
    for t in np.round(np.arange(0.1, 0.95, 0.1), 1):
        fig, axs = plt.subplots(2, 2, figsize=(12, 12 * (lim[3] - lim[2]) / (lim[1] - lim[0]) + 1))
        for r, v in enumerate(VARIANTS):
            for c, cut in enumerate((None, CUT)):
                prob, origin, trs = maps[(v, cut)]
                area = (prob >= t).sum() * RES * RES
                draw_prob(axs[r, c], prob, origin, [], lim,
                          f"{LABEL[v]}, {'no cutoff' if cut is None else f'cut at {CUT} s'} ({area:,.0f} m²)", thresh=t)
        fig.suptitle(f"{max_n} walks, walkable = prob >= {t:.1f}", fontsize=15, fontweight="bold")
        fig.tight_layout()
        save(fig, out / f"t{int(round(t * 10)):02d}.png")
        print("threshold", t, flush=True)


def time_lapse(model, T, lim, max_n):
    out = OUT / "time_lapse"
    for cut in range(10, 190, 10):
        fig, axs = plt.subplots(1, 2, figsize=(13, 6.5 * (lim[3] - lim[2]) / (lim[1] - lim[0]) + 0.8))
        for ax, v in zip(axs, VARIANTS):
            trs = [d.cut_trace(t, cut) for t in T[v][:max_n]]
            prob, origin = run_aptgan(model, trs)
            draw_prob(ax, prob, origin, trs, lim, LABEL[v])
        fig.suptitle(f"{max_n} walks, each cut at {cut} s of recorded walking", fontsize=13, fontweight="bold")
        fig.tight_layout()
        save(fig, out / f"c{cut:03d}.png")
        print("time_lapse", cut, flush=True)


def single_walks(max_n):
    out = OUT / "single_walks"
    raw = {}
    with np.load(d.trace_path("fixed")) as f:
        count = sum(k.endswith("_pos") for k in f.files)
        pos = [f[f"trace_{i}_pos"].astype(float) for i in range(count)]
        ts = [f[f"trace_{i}_t"] for i in range(count)]
        norths = [float(f[f"trace_{i}_north"]) if f"trace_{i}_north" in f.files else None for i in range(count)]
    heads, info = d.walkin_headings(pos, norths)
    line = [d.line_heading(p) for p in pos]
    fixed = [d.to_door_frame(p, hh) for p, hh in zip(pos, heads)]
    unfixed = [d.to_door_frame(p) for p in pos]
    pts = np.concatenate(fixed + unfixed); lo, hi = pts.min(0) - 4, pts.max(0) + 4
    rows = []
    for i in range(count):
        p = pos[i]
        moving = np.r_[False, np.any(np.diff(p, axis=0) != 0, axis=1)]
        diff = None if norths[i] is None or line[i] is None else float(np.degrees(np.angle(np.exp(1j * (heads[i] - line[i])))))
        rows.append({"index": i, "total_min": round((ts[i][-1] - ts[i][0]) / 60, 2),
                     "walking_min": round(moving.sum() / d.HZ / 60, 2),
                     "path_m": round(float(np.hypot(*np.diff(p, axis=0).T).sum()), 1),
                     "compass_north_deg": None if norths[i] is None else round(float(np.degrees(norths[i])), 1),
                     "compass_minus_linefit_deg": None if diff is None else round(diff, 1)})
        fig, ax = plt.subplots(figsize=(6.5, 6.5 * (hi[1] - lo[1]) / (hi[0] - lo[0]) + 0.5))
        ax.plot(*unfixed[i].T, color="tab:orange", lw=1.2, label="line fit (unfixed)")
        ax.plot(*fixed[i].T, color="tab:blue", lw=1.2, label="compass (fixed)")
        ax.scatter([0], [0], marker="s", s=40, c="cyan", edgecolors="k", zorder=5, label="door")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"walk {i}: {rows[-1]['walking_min']} min walking, {rows[-1]['path_m']:.0f} m"
                     + (f", compass vs line fit {diff:+.0f}°" if diff is not None else ""), fontsize=10)
        save(fig, out / f"walk{i:02d}.png")
    with open(OUT / "walks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("single walks", count, info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=50)
    ap.add_argument("--only", default="map_traces,heatmap_time,thresholds,time_lapse,single_walks")
    ap.add_argument("--heat-step", type=int, default=10, help="seconds between heatmap_time frames")
    a = ap.parse_args()
    sets = a.only.split(",")
    model = load_model()
    T = all_traces(a.max_n)
    lim = limits(T)
    store = None
    if "map_traces" in sets:
        store = map_traces(model, T, lim, a.max_n)
    elif (OUT / "map_traces" / "probs.npz").exists():
        store = dict(np.load(OUT / "map_traces" / "probs.npz"))
    if "heatmap_traces" in sets:     # old set: latest position of the first n walks (replaced by heatmap_time)
        heatmap_traces(model, T, lim, a.max_n, store)
    if "heatmap_time" in sets:
        heatmap_time(model, a.heat_step)
    if "thresholds" in sets:
        thresholds(model, T, lim, a.max_n, store)
    if "time_lapse" in sets:
        time_lapse(model, T, lim, a.max_n)
    if "single_walks" in sets:
        single_walks(a.max_n)
