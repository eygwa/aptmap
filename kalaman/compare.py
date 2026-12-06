"""No-Kalman vs Kalman traces -> aptgan, scored against the aerial photo of the site.

Variants (all from the same RoNIN velocities):
  A  no_kalman    current server pipeline: each walk rotated by its own door-frame line fit
  B  compass      one constant compass offset per walk (circular mean of clean readings)
  C  kalman       time-varying offset from the Kalman filter + RTS smoother (kalman_heading.py)

B and C are north-referenced, then the whole set is rotated by ONE common angle (the site's walk-in
bearing) into the door frame aptgan expects, so the compass decides how walks line up with each other.

"Truth" is hand-placed on site_aerial.webp (north-up): the start point, the scale, and a polygon
around the fenced pool / courtyard core the walker avoids. Pixel coords below. These are rough.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
from kf_lib import integrate                                    # noqa: E402
from kalman_heading import kalman_offset, to_north              # noqa: E402
from drawmap_supp import to_door_frame, canvas_for, pad_canvas, KEEP_PAD, WALK_THRESH  # noqa: E402
from rasterize import RES, rasterize_x                          # noqa: E402
from writetrace_supp import insert_pauses                       # noqa: E402
from models import load_generator                               # noqa: E402

# ---- site "truth" (hand placed on the aerial photo, north-up) ----
PX_PER_M = 13.0                       # from stall spacing (~36 px / 2.7 m) and car length (~60 px / 4.7 m)
START_PX = np.array([1230.0, 870.0])  # gap on the far side of the right-hand lot
WALKIN_BEARING = 255.0                # deg; "left" along the site grid, which is rotated ~15 deg CCW
CORE_PX = np.array([[405, 765], [560, 715], [700, 690], [960, 700], [975, 875],
                    [700, 890], [560, 870], [420, 865]], float)   # fenced pool + courtyard

RUNS = HERE / "out" / "ronin_runs.pkl"
OUT = HERE / "out"


def door_to_north(p, bearing=WALKIN_BEARING):
    """door frame (+y = walk-in) -> north-up (x east, y north) with the walk-in along `bearing`"""
    a = -np.radians(bearing)          # rotate +y (bearing 0) clockwise by `bearing`
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ R.T


def north_to_door(p, bearing=WALKIN_BEARING):
    a = np.radians(bearing)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ R.T


def to_px(p_north):
    """north-up metres from the start -> image pixels (image y grows downward)"""
    return START_PX + np.column_stack([p_north[:, 0], -p_north[:, 1]]) * PX_PER_M


def variants(runs):
    """{name: [door-frame (T,2) 20 Hz positions]} plus t per walk"""
    out = {"no_kalman": [], "compass": [], "kalman": []}
    for d in runs:
        out["no_kalman"].append(to_door_frame(integrate(d["vel"])))
        th, _, used = kalman_offset(d["t"], d["north"], d["total"])
        const = np.angle(np.mean(np.exp(1j * d["north"][used])))
        out["compass"].append(north_to_door(integrate(to_north(d["vel"], np.full(len(th), const)))))
        out["kalman"].append(north_to_door(integrate(to_north(d["vel"], th))))
    return out


def to_10hz_with_pauses(runs, traces, seed=0):
    """what the server stores: 10 Hz positions with 1-10 min pauses at the rest marks"""
    rng = np.random.default_rng(seed)
    res = []
    for d, p in zip(runs, traces):
        t, q, _ = insert_pauses(d["t"][::2], p[::2], d["rest_t"], hz=10, rng=rng)
        res.append(q)
    return res


@torch.no_grad()
def aptgan(model, traces):
    origin, shape = canvas_for(traces)
    X = rasterize_x(traces, origin, shape, hz=10)
    Xp, crop = pad_canvas(X)
    prob = torch.sigmoid(model(torch.from_numpy(Xp)[None]))[0, 0].numpy()[crop]
    return Xp[(slice(None), *crop)], prob, origin - KEEP_PAD * RES


def core_scores(prob, origin, core_path):
    """mean walkable prob / share >= thresh inside the core vs in a 6 m band of walked space around it"""
    H, W = prob.shape
    yy, xx = np.mgrid[0:H, 0:W]
    pts_door = np.column_stack([origin[0] + (xx.ravel() + .5) * RES, origin[1] + (yy.ravel() + .5) * RES])
    px = to_px(door_to_north(pts_door))
    inside = core_path.contains_points(px).reshape(H, W)
    from scipy.ndimage import distance_transform_edt
    ring = (~inside) & (distance_transform_edt(~inside) * RES <= 6)
    if inside.sum() == 0:
        return None
    return {"core_mean_prob": float(prob[inside].mean()), "core_walkable": float((prob[inside] >= WALK_THRESH).mean()),
            "ring_mean_prob": float(prob[ring].mean()), "ring_walkable": float((prob[ring] >= WALK_THRESH).mean()),
            "core_on_canvas_m2": float(inside.sum() * RES * RES)}


def trace_scores(traces_door, core_path):
    """share of walked metres that land inside the core (should be ~0: the walker never enters it)"""
    tot = inside = 0.0
    for p in traces_door:
        px = to_px(door_to_north(p))
        step = np.r_[0, np.hypot(*np.diff(p, axis=0).T)]
        tot += step.sum()
        inside += step[core_path.contains_points(px)].sum()
    return {"path_m": round(tot, 1), "path_in_core_frac": round(inside / tot, 3)}


def main():
    runs = pickle.load(open(RUNS, "rb"))
    core_path = MPath(CORE_PX)
    model, _ = load_generator(HERE.parent / "server" / "aptgan_best.pt", device="cpu")
    model.eval()
    results = {}
    store = {}
    for name, tr in variants(runs).items():
        t10 = to_10hz_with_pauses(runs, tr)
        X, prob, origin = aptgan(model, t10)
        results[name] = {**trace_scores(tr, core_path), **(core_scores(prob, origin, core_path) or {})}
        store[name] = {"traces": tr, "X": X, "prob": prob, "origin": origin}
    pickle.dump(store, open(OUT / "compare_store.pkl", "wb"))
    json.dump(results, open(OUT / "compare_results.json", "w"), indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
