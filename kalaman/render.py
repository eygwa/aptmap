"""Overlay each variant's traces and aptgan output on the aerial photo."""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
from compare import CORE_PX, START_PX, PX_PER_M, door_to_north, north_to_door, to_px  # noqa: E402
from rasterize import RES  # noqa: E402
from drawmap_supp import WALK_THRESH  # noqa: E402

img = np.asarray(Image.open(HERE / "site_aerial.webp").convert("RGB"))
store = pickle.load(open(HERE / "out" / "compare_store.pkl", "rb"))
H, W = img.shape[:2]


def prob_on_image(prob, origin):
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    north = np.column_stack([(xx.ravel() - START_PX[0]) / PX_PER_M, -(yy.ravel() - START_PX[1]) / PX_PER_M])
    d = north_to_door(north)
    c = np.floor((d[:, 0] - origin[0]) / RES).astype(int)
    r = np.floor((d[:, 1] - origin[1]) / RES).astype(int)
    ok = (r >= 0) & (r < prob.shape[0]) & (c >= 0) & (c < prob.shape[1])
    out = np.full(H * W, np.nan)
    out[ok] = prob[r[ok], c[ok]]
    return out.reshape(H, W)


names = list(store)
fig, axs = plt.subplots(len(names), 3, figsize=(15, 6.2 * len(names)))
colors = plt.get_cmap("tab10").colors
core = np.vstack([CORE_PX, CORE_PX[:1]])
for row, name in zip(axs, names):
    s = store[name]
    row[0].imshow(img)
    for i, p in enumerate(s["traces"]):
        px = to_px(door_to_north(p))
        row[0].plot(px[:, 0], px[:, 1], color=colors[i % 10], lw=1.2)
    row[0].set_title(f"{name}: traces on site")
    pi = prob_on_image(s["prob"], s["origin"])
    row[1].imshow(img)
    row[1].imshow(pi, cmap="magma", vmin=0, vmax=1, alpha=0.6)
    row[1].set_title("aptgan walkable prob")
    row[2].imshow(img)
    row[2].imshow(np.where(np.isnan(pi), np.nan, (pi >= WALK_THRESH).astype(float)), cmap="gray", vmin=0, vmax=1, alpha=0.6)
    row[2].set_title(f"walkable >= {WALK_THRESH}")
    for ax in row:
        ax.plot(core[:, 0], core[:, 1], "c--", lw=2)
        ax.scatter(*START_PX, marker="s", c="cyan", edgecolors="k", s=60, zorder=5)
        ax.set_xlim(-150, W + 150); ax.set_ylim(H + 150, -150); ax.axis("off")
fig.tight_layout()
fig.savefig(HERE / "out" / "compare_overlay.png", dpi=70)
