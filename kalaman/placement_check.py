"""Two placement-free / placement-robust checks.

1. agreement: walks reuse the same corridors, so better-aligned walks lie closer to each other.
   For every walked metre, distance to the nearest point of any OTHER walk (median, p75), and the
   area the whole set covers at 1 m (smaller = tighter).
2. best-case placement: give every variant the same freedom to move the start (+-8 m), rotate
   (+-12 deg) and rescale (11-15 px/m), and see how little of its path it can keep inside the core.
"""
import pickle, sys, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from matplotlib.path import Path as MPath
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
import compare as C

store = pickle.load(open(HERE / "out" / "compare_store.pkl", "rb"))
core = MPath(C.CORE_PX)
res = {}
for name, s in store.items():
    tr = [p[::4] for p in s["traces"]]           # 5 Hz is plenty
    d_all = []
    for i, p in enumerate(tr):
        others = np.concatenate([q for j, q in enumerate(tr) if j != i])
        d, _ = cKDTree(others).query(p)
        d_all.append(d)
    d_all = np.concatenate(d_all)
    pts = np.concatenate(tr)
    cells = np.unique(np.floor(pts / 1.0).astype(int), axis=0)
    # best-case placement
    best = (1, None)
    for dx in np.arange(-8, 8.1, 1):
        for dy in np.arange(-8, 8.1, 1):
            for rot in np.arange(-12, 12.1, 3):
                for ppm in (11, 13, 15):
                    tot = inn = 0
                    for p in tr:
                        n = C.door_to_north(p, C.WALKIN_BEARING + rot) + [dx, dy]
                        px = C.START_PX + np.column_stack([n[:, 0], -n[:, 1]]) * ppm
                        st = np.r_[0, np.hypot(*np.diff(p, axis=0).T)]
                        tot += st.sum(); inn += st[core.contains_points(px)].sum()
                    if inn / tot < best[0]:
                        best = (inn / tot, (dx, dy, rot, ppm))
    res[name] = {"nn_median_m": round(float(np.median(d_all)), 2), "nn_p75_m": round(float(np.percentile(d_all, 75)), 2),
                 "frac_within_2m_of_another_walk": round(float((d_all <= 2).mean()), 3),
                 "area_1m_cells_m2": int(len(cells)),
                 "best_path_in_core_frac": round(best[0], 3), "best_placement(dx,dy,rot,px/m)": best[1]}
print(json.dumps(res, indent=1))
json.dump(res, open(HERE / "out" / "placement_check.json", "w"), indent=1)
