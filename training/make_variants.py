"""
Make new floor plans by editing the hand-traced ones in floorplan_training_sets/.

    python make_variants.py --parents 06 09 13 --n 5          # 5 variants of each
    python make_variants.py --parents train --n 20            # every training plan

Each variant = one parent + one seed. We work in meters in the door frame (door at 0,0, +y into the building):
  1. interior edits (2-4): shelves, doorways, partitions, closed rooms
  2. whole-building edits: mirror, stretch, new entrance
  3. POI reshuffle: weights, dwell times, small moves, a few dropped
  4. checks; if any fail we throw the variant away and try the next seed

Output loads with the same loadPlan() as the originals (scale 1, so "px" are meters).
Split by PARENT, never by variant: a variant of a test building is still that building.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib

import numpy as np
from matplotlib.path import Path
from scipy.ndimage import distance_transform_edt, label

HERE = pathlib.Path(__file__).resolve().parent
SRC, OUT = HERE / "floorplan_training_sets", HERE / "floorplan_variants"
TEST, VAL = ["16", "18"], ["05", "12"]
TRAIN = [f"{i:02d}" for i in range(1, 19) if f"{i:02d}" not in TEST + VAL]

RES = 0.1                  # same grid as FloorPlan.rasterize
MARGIN = 0.25              # every POI must be reachable with this much clearance
MIN_AISLE = 0.9            # m; parents that are already tighter may keep (90% of) what they have
EIGHT = np.ones((3, 3))


# ---------------------------------------------------------------- plan in / out

class Plan:
    """outline (N,2); obs: dicts poly/kind/group; pois: dicts name/c/r/w/d/(group). All meters, door frame."""

    def __init__(self, outline, obs, pois):
        self.outline, self.obs, self.pois = np.asarray(outline, float), obs, pois
        self.touched = set()                                        # groups already edited: one edit per group

    def copy(self):
        return copy.deepcopy(self)

    def map(self, f, rscale=1.0):
        self.outline = f(self.outline)
        for o in self.obs:
            o["poly"] = f(o["poly"])
        for p in self.pois:
            p["c"] = f(p["c"][None])[0]
            if "group" not in p:
                p["r"] *= rscale

    def members(self, g):
        return [o for o in self.obs if o["group"] == g]


def load(pid):
    d = json.load(open(SRC / f"{pid}.json"))
    s, (dx, dy), (ix, iy) = d["scale_m_per_px"], d["door_px"], d["door_inward_px"]
    th = math.pi / 2 - math.atan2(-iy, ix)
    c, sn = math.cos(th), math.sin(th)

    def tf(pts):
        p = np.asarray(pts, float)
        x, y = (p[:, 0] - dx) * s, -(p[:, 1] - dy) * s
        return np.column_stack([x * c - y * sn, x * sn + y * c])

    obs = [dict(poly=tf(o), kind=k, group=g) for o, k, g in zip(d["obstacles"], d["obstacle_kinds"], d["obstacle_groups"])]
    pois = []
    for p in d["pois"]:
        q = dict(name=p["name"], c=tf([p["center_px"]])[0], r=p["radius_px"] * s, w=p["weight"], d=list(p["dwell_min"]))
        if "group" in p:
            q["group"] = p["group"]
        pois.append(q)
    return Plan(tf(d["outline"]), obs, pois), d


def save(plan, path, parent_doc, info):
    px = lambda a: [[round(float(x), 4), round(float(-y), 4)] for x, y in a]
    tot = sum(p["w"] for p in plan.pois)
    doc = dict(
        source=parent_doc["source"], variant=info, scale_m_per_px=1.0, scale_note="variant: coordinates are already meters",
        door_px=[0.0, 0.0], door_inward_px=[0.0, -1.0], outline=px(plan.outline),
        obstacles=[px(o["poly"]) for o in plan.obs], obstacle_kinds=[o["kind"] for o in plan.obs], obstacle_groups=[o["group"] for o in plan.obs],
        pois=[dict(name=p["name"], center_px=px(p["c"][None])[0], radius_px=round(float(p["r"]), 4), weight=float(0.9 * p["w"] / tot),
                   dwell_min=[round(float(x), 2) for x in p["d"]], **({"group": p["group"]} if "group" in p else {})) for p in plan.pois],
        notes=parent_doc["notes"])
    json.dump(doc, open(path, "w"), indent=1)


# ---------------------------------------------------------------- raster

class Raster:
    def __init__(self, plan):
        lo, hi = plan.outline.min(0) - 1.0, plan.outline.max(0) + 1.0
        self.o = lo
        self.gx, self.gy = np.arange(lo[0], hi[0], RES) + RES / 2, np.arange(lo[1], hi[1], RES) + RES / 2
        self.shape = (len(self.gy), len(self.gx))
        self.shell = self.poly(plan.outline)
        blocked = np.zeros(self.shape, bool)
        for o in plan.obs:
            self.poly(o["poly"], blocked)
        self.walk = self.shell & ~blocked
        self.clr = distance_transform_edt(self.walk) * RES

    def poly(self, pts, into=None):
        m = np.zeros(self.shape, bool) if into is None else into
        lo, hi = pts.min(0), pts.max(0)
        c0, c1 = np.clip(((lo[0] - self.o[0]) / RES - 1, (hi[0] - self.o[0]) / RES + 2), 0, self.shape[1]).astype(int)
        r0, r1 = np.clip(((lo[1] - self.o[1]) / RES - 1, (hi[1] - self.o[1]) / RES + 2), 0, self.shape[0]).astype(int)
        if c1 > c0 and r1 > r0:
            X, Y = np.meshgrid(self.gx[c0:c1], self.gy[r0:r1])
            m[r0:r1, c0:c1] |= Path(pts).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
        return m

    def cell(self, p):
        r, c = int((p[1] - self.o[1]) / RES), int((p[0] - self.o[0]) / RES)
        return (r, c) if 0 <= r < self.shape[0] and 0 <= c < self.shape[1] else None

    def at(self, a, p):
        c = self.cell(p)
        return a[c] if c is not None else a.dtype.type(0)

    def xy(self, rc):
        return np.array([self.gx[rc[1]], self.gy[rc[0]]])

    def reach(self, margin):
        lab, _ = label(self.clr >= margin - 1e-9, structure=EIGHT)
        k = self.at(lab, (0.0, 0.6))
        return (lab == k) if k else np.zeros(self.shape, bool)


def problems(plan, r=None):
    """Why this plan is not usable (empty list = fine)."""
    r = r or Raster(plan)
    shell, out = Path(plan.outline), []
    if not shell.contains_point((0, 0.5)) or shell.contains_point((0, -0.5)):
        out.append("door not on a bottom wall")
    if r.at(r.clr, (0.0, 0.6)) < 0.3 or not all(r.at(r.walk, (x, y)) for x in (-0.3, 0.0, 0.3) for y in np.arange(0.12, 0.61, 0.06)):
        out.append("door blocked")                                  # the whole doorway must be open, right from the wall
    r1, r2 = r.reach(0.1), r.reach(MARGIN)
    if (r.walk & ~r1).sum() * RES ** 2 > 1.0:
        out.append("sealed pocket")
    pinched, n = label((r.clr >= MARGIN) & ~r2, structure=EIGHT)
    if n and max(np.bincount(pinched.ravel())[1:]) * RES ** 2 > 3.0:
        out.append("area only reachable by squeezing")
    if len(plan.pois) < 4:
        out.append("too few POIs")
    for p in plan.pois:
        if not r.at(r2, p["c"]):
            out.append(f"POI {p['name']} unreachable")
            break
    return out


# ---------------------------------------------------------------- shelves

def rect_axes(poly):
    """center, unit long axis, length, thickness of a 4-point rectangle."""
    e0, e1 = poly[1] - poly[0], poly[2] - poly[1]
    a, b = (e0, e1) if np.hypot(*e0) >= np.hypot(*e1) else (e1, e0)
    L, t = np.hypot(*a), np.hypot(*b)
    return poly.mean(0), a / L, L, t


class Block:
    """A shelf group as rows in its own (u along shelf, v across) frame: rows = [v, u0, u1]."""

    def __init__(self, u, rows, t):
        self.u, self.v, self.rows, self.t = u, np.array([-u[1], u[0]]), sorted(rows), t

    @classmethod
    def parse(cls, plan, g):
        ms = plan.members(g)
        if len(ms) < 2 or any(len(o["poly"]) != 4 for o in ms):
            return None
        ax = [rect_axes(o["poly"]) for o in ms]
        u = ax[0][1]
        v = np.array([-u[1], u[0]])
        if any(abs(a[1] @ u) < math.cos(math.radians(4)) for a in ax):
            return None
        if max(a[3] for a in ax) > 1.2 * min(a[3] for a in ax):
            return None                                             # mixed thicknesses: leave this block alone
        rows = sorted([float(c @ v), float(c @ u - L / 2), float(c @ u + L / 2)] for c, _, L, _ in ax)
        if any(b[0] - a[0] < 0.6 for a, b in zip(rows[:-1], rows[1:])):
            return None                                             # two shelves in one row: irregular
        return cls(u, rows, float(np.median([a[3] for a in ax])))

    def pitch(self):
        return float(np.median(np.diff([r[0] for r in self.rows])))

    def min_aisle(self):
        gaps = [b[0] - a[0] - self.t for a, b in zip(self.rows[:-1], self.rows[1:]) if min(a[2], b[2]) > max(a[1], b[1])]
        return min(gaps) if gaps else 9.0

    def polys(self):
        out = []
        for v, a, b in self.rows:
            h = self.t / 2
            out.append(np.array([self.u * x + self.v * y for x, y in ((a, v - h), (b, v - h), (b, v + h), (a, v + h))]))
        return out

    def stops(self):
        """Browsing POI centers: both ends of each aisle, one in the middle if the aisle is short."""
        out = []
        for p, q in zip(self.rows[:-1], self.rows[1:]):
            if q[0] - p[0] > 3.5 or q[0] - p[0] - self.t < 0.5:
                continue
            v, a, b = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2
            us = [(a + b) / 2] if b - a < 3 else [a + 0.65, b - 0.65]
            out += [self.u * x + self.v * v for x in us]
        return out

    def write(self, plan, g, weight=None):
        plan.touched.add(g)
        old = [p for p in plan.pois if p.get("group") == g]
        w = weight if weight is not None else sum(p["w"] for p in old)
        plan.obs = [o for o in plan.obs if o["group"] != g] + [dict(poly=q, kind="shelf", group=g) for q in self.polys()]
        plan.pois = [p for p in plan.pois if p.get("group") != g]
        st = self.stops()
        tag = g.replace("shelf_", "")
        plan.pois += [dict(name=f"aisle_{tag}_{i}", c=c, r=0.25, w=w / len(st), d=[1, 3], group=g) for i, c in enumerate(st)] if w else []


def shelf_groups(plan):
    return sorted({o["group"] for o in plan.obs if o["kind"] == "shelf"})


def blocks(plan):
    out = {}
    for g in shelf_groups(plan):
        b = Block.parse(plan, g) if g not in plan.touched else None
        if b:
            out[g] = b
    return out


def shelves_fit(plan, new, g, old=None):
    """New shelves must be inside, not overlap anything else, and not create slivers the parent didn't have."""
    others = Plan(plan.outline, [o for o in plan.obs if o["group"] != g], [])
    r = Raster(others)

    def gap(b):
        m = np.zeros(r.shape, bool)
        for q in b.polys():
            r.poly(q, m)
        return float(r.clr[m].min()) if m.any() else 0.0

    was = gap(old) if old else 9.0
    if old is None and any(np.hypot(*q.T).min() < 3.0 for q in new.polys()):
        return False                                                # keep the entrance clear
    return gap(new) >= min(was, 0.8) - 0.05


def op_drop_rows(p, rng, info):
    c = [(g, b) for g, b in blocks(p).items() if len(b.rows) >= 4]
    if not c:
        return False
    g, b = c[rng.integers(len(c))]
    n = int(rng.integers(1, max(2, len(b.rows) // 3 + 1)))
    rows = list(b.rows)
    if rng.random() < 0.6:
        rows = rows[n:] if rng.random() < 0.5 else rows[:-n]        # block gets shorter
    else:
        i = int(rng.integers(1, len(rows) - n)) if len(rows) - n > 1 else 1
        del rows[i:i + n]                                           # a gap opens in the middle
    if len(rows) < 2:
        return False
    Block(b.u, rows, b.t).write(p, g)
    info.append(f"drop {n} rows from {g}")
    return True


def op_add_rows(p, rng, info):
    c = list(blocks(p).items())
    if not c:
        return False
    g, b = c[rng.integers(len(c))]
    rows, pt, added = list(b.rows), max(b.pitch(), MIN_AISLE + b.t), 0
    end = rng.random() < 0.5
    for _ in range(int(rng.integers(1, 4))):
        ref = rows[-1] if end else rows[0]
        nr = [ref[0] + (pt if end else -pt), ref[1], ref[2]]
        if not shelves_fit(p, Block(b.u, [nr], b.t), g, None):
            break
        rows = rows + [nr] if end else [nr] + rows
        added += 1
    if not added:
        return False
    Block(b.u, rows, b.t).write(p, g)
    info.append(f"add {added} rows to {g}")
    return True


def op_shift_shelves(p, rng, info):
    c = list(blocks(p).items())
    if not c:
        return False
    g, b = c[rng.integers(len(c))]
    for _ in range(6):
        du, dv = rng.uniform(-1.5, 1.5, 2)
        n = Block(b.u, [[v + dv, x + du, y + du] for v, x, y in b.rows], b.t)
        if math.hypot(du, dv) > 0.4 and shelves_fit(p, n, g, b):
            n.write(p, g)
            info.append(f"shift {g} by {du:.1f},{dv:.1f} m")
            return True
    return False


def op_turn_shelves(p, rng, info):
    c = [(g, b) for g, b in blocks(p).items() if len(b.rows) >= 3 and min(r[2] - r[1] for r in b.rows) > 2.5]
    if not c:
        return False
    g, b = c[rng.integers(len(c))]
    v0, v1 = b.rows[0][0] - b.t / 2, b.rows[-1][0] + b.t / 2
    u0, u1 = max(r[1] for r in b.rows), min(r[2] for r in b.rows)   # footprint shared by every row
    if u1 - u0 < 2.0 or v1 - v0 < 2.0:
        return False
    pt = max(b.pitch(), MIN_AISLE + b.t) * rng.uniform(1.0, 1.15)
    n = int((u1 - u0 - b.t) // pt) + 1
    if n < 2:
        return False
    s0 = u0 + (u1 - u0 - (n - 1) * pt) / 2
    # new long axis is the old v; new across axis is -old u. Long runs are split by cross aisles
    k = int(math.ceil((v1 - v0) / 9.0))
    cross = 1.3
    seg = (v1 - v0 - (k - 1) * cross) / k
    w = sum(q["w"] for q in p.pois if q.get("group") == g)
    parts = [Block(b.v, [[-(s0 + i * pt), v0 + j * (seg + cross), v0 + j * (seg + cross) + seg] for i in range(n)], b.t) for j in range(k)]
    if seg < 2.0 or not all(shelves_fit(p, q, g, b) for q in parts):
        return False
    for j, q in enumerate(parts):
        q.write(p, g if j == 0 else f"{g}_t{j}", w / k)
    info.append(f"turn {g} 90 deg" + (f", in {k} sections" if k > 1 else ""))
    return True


def op_repitch(p, rng, info):
    c = [(g, b) for g, b in blocks(p).items() if len(b.rows) >= 4]
    if not c:
        return False
    g, b = c[rng.integers(len(c))]
    span = b.rows[-1][0] - b.rows[0][0]
    pt = max(b.pitch() * rng.uniform(0.85, 1.5), MIN_AISLE + b.t)
    n = int(span // pt) + 1
    if n < 2 or n == len(b.rows):
        return False
    rows = []
    for v in np.linspace(b.rows[0][0], b.rows[-1][0], n):
        near = min(b.rows, key=lambda r: abs(r[0] - v))
        rows.append([float(v), near[1], near[2]])
    new = Block(b.u, rows, b.t)
    if new.min_aisle() < MIN_AISLE - 0.01 or not shelves_fit(p, new, g, b):
        return False
    new.write(p, g)
    info.append(f"respace {g}: {len(b.rows)} to {n} rows")
    return True


def op_cross_aisle(p, rng, info):
    c = [(g, b) for g, b in blocks(p).items() if min(r[2] - r[1] for r in b.rows) > 6]
    if not c:
        return False
    g, b = c[rng.integers(len(c))]
    u = np.mean([(r[1] + r[2]) / 2 for r in b.rows]) + rng.uniform(-0.8, 0.8)
    h = rng.uniform(1.1, 1.6) / 2
    if any(r[1] > u - h - 1.2 or r[2] < u + h + 1.2 for r in b.rows):
        return False
    w = sum(q["w"] for q in p.pois if q.get("group") == g)
    Block(b.u, [[v, x, u - h] for v, x, _ in b.rows], b.t).write(p, g, w / 2)
    Block(b.u, [[v, u + h, y] for v, _, y in b.rows], b.t).write(p, g + "x", w / 2)
    info.append(f"cross aisle through {g}")
    return True


def op_shelves_to_seating(p, rng, info):
    c = [(g, b) for g, b in blocks(p).items() if len(b.rows) >= 3]
    if len(c) < 2:
        return False
    g, b = c[rng.integers(len(c))]
    pts = np.vstack(b.polys())
    w = sum(q["w"] for q in p.pois if q.get("group") == g)
    size = min(np.ptp(pts @ b.u), np.ptp(pts @ b.v))
    p.obs = [o for o in p.obs if o["group"] != g]
    p.pois = [q for q in p.pois if q.get("group") != g]
    p.pois.append(dict(name=f"seating_{g}", c=(pts.min(0) + pts.max(0)) / 2, r=min(3.0, 0.4 * size), w=max(w, 0.03) * 1.2, d=[20, 60]))
    info.append(f"replace {g} with seating")
    return True


def local_axis(plan, c):
    """Direction of the nearest straight wall (outline or interior), so new pieces line up with their own wing."""
    nxt = np.roll(plan.outline, -1, 0)
    segs = [(p, q) for p, q in zip(plan.outline, nxt) if np.hypot(*(q - p)) > 2.0]
    for o in plan.obs:
        if o["kind"] == "wall" and len(o["poly"]) == 4:
            c0, u, L, _ = rect_axes(o["poly"])
            if L > 2.0:
                segs.append((c0 - u * L / 2, c0 + u * L / 2))

    def dist(seg):
        p, q = seg
        t = np.clip((c - p) @ (q - p) / ((q - p) @ (q - p)), 0, 1)
        return np.hypot(*(p + t * (q - p) - c))

    p, q = min(segs, key=dist)
    return (q - p) / np.hypot(*(q - p))


def op_new_shelves(p, rng, info):
    r = Raster(p)
    cells = np.argwhere(r.reach(MARGIN) & (r.clr > 2.6))
    if not len(cells):
        return False
    for _ in range(12):
        c = r.xy(cells[rng.integers(len(cells))])
        ax = local_axis(p, c)
        u = ax if rng.random() < 0.5 else np.array([-ax[1], ax[0]])
        v = np.array([-u[1], u[0]])
        L, n, pt = rng.uniform(3, 8), int(rng.integers(2, 6)), rng.uniform(1.5, 1.8)
        b = Block(u, [[c @ v + (i - (n - 1) / 2) * pt, c @ u - L / 2, c @ u + L / 2] for i in range(n)], 0.55)
        hu, hv = L / 2, (n - 1) * pt / 2 + 0.3                      # half size of the block
        near = lambda q: math.hypot(max(abs((q["c"] - c) @ u) - hu, 0), max(abs((q["c"] - c) @ v) - hv, 0))
        if any(near(q) < max(0.7 * q["r"], 0.5) for q in p.pois) or not shelves_fit(p, b, "_", None):
            continue
        g = f"shelf_new{len(info)}"
        b.write(p, g, 0.04 * sum(q["w"] for q in p.pois))
        info.append(f"new shelf block, {n} rows of {L:.1f} m")
        return True
    return False


# ---------------------------------------------------------------- walls

class Wall:
    """A straight wall group as intervals along its axis; the spaces between intervals are doorways."""

    def __init__(self, u, off, iv, t):
        self.u, self.v, self.off, self.iv, self.t = u, np.array([-u[1], u[0]]), off, sorted(iv), t

    @classmethod
    def parse(cls, plan, g):
        ms = plan.members(g)
        if any(len(o["poly"]) != 4 for o in ms):
            return None
        ax = [rect_axes(o["poly"]) for o in ms]
        u, t = max(ax, key=lambda a: a[2])[1], min(a[3] for a in ax)
        v = np.array([-u[1], u[0]])
        off = [float(c @ v) for c, *_ in ax]
        pr = [(o["poly"] @ u, o["poly"] @ v) for o in ms]
        if np.ptp(off) > 0.12 or any(np.ptp(q) > t + 0.15 for _, q in pr):
            return None                                             # bent or curved
        return cls(u, float(np.mean(off)), [[float(a.min()), float(a.max())] for a, _ in pr], t)

    def gaps(self):
        return [(i, a[1], b[0]) for i, (a, b) in enumerate(zip(self.iv[:-1], self.iv[1:])) if 0.7 < b[0] - a[1] < 2.6]

    def pt(self, s, d=0.0):
        return self.u * s + self.v * (self.off + d)

    def polys(self):
        h = self.t / 2
        return [np.array([self.pt(a, -h), self.pt(b, -h), self.pt(b, h), self.pt(a, h)]) for a, b in self.iv if b - a > 0.05]

    def write(self, plan, g):
        plan.touched.add(g)
        plan.obs = [o for o in plan.obs if o["group"] != g] + [dict(poly=q, kind="wall", group=g) for q in self.polys()]


def walls(plan):
    out = {}
    for g in sorted({o["group"] for o in plan.obs if o["kind"] == "wall"}):
        w = Wall.parse(plan, g) if g not in plan.touched else None
        if w:
            out[g] = w
    return out


def op_move_doorway(p, rng, info):
    c = [(g, w, k) for g, w in walls(p).items() for k in w.gaps()]
    if not c:
        return False
    g, w, (i, a, b) = c[rng.integers(len(c))]
    lo, hi, wd = w.iv[i][0] + 0.3, w.iv[i + 1][1] - 0.3, b - a
    if hi - lo < wd + 0.8:
        return False
    s = rng.uniform(lo, hi - wd)
    if abs(s - a) < 0.6:
        return False
    iv = [list(x) for x in w.iv]
    iv[i][1], iv[i + 1][0] = s, s + wd
    n = Wall(w.u, w.off, iv, w.t)
    n.write(p, g)
    r = Raster(p)
    if any(r.at(r.clr, n.pt(s + wd / 2, d)) < 0.35 for d in (-0.7, 0, 0.7)):
        return False                                                # opens onto a wall or shelf
    info.append(f"move doorway in {g} by {s - a:.1f} m")
    return True


def op_remove_partition(p, rng, info):
    r = Raster(p)
    c = []
    for g, w in walls(p).items():
        a, b = w.iv[0][0], w.iv[-1][1]
        if 2 < b - a < 14:
            s = np.linspace(a + 0.4, b - 0.4, 12)
            if all(np.mean([r.at(r.walk, w.pt(x, d)) for x in s]) > 0.7 for d in (-w.t / 2 - 0.5, w.t / 2 + 0.5)):
                c.append(g)                                         # open floor on both sides
    if not c:
        return False
    g = c[rng.integers(len(c))]
    p.obs = [o for o in p.obs if o["group"] != g]
    info.append(f"remove partition {g}")
    return True


def rects_from_mask(m, r, limit=30):
    """Cover a cell mask with a few rectangles (merging identical runs in consecutive rows)."""
    open_, done = {}, []
    for i in range(m.shape[0] + 1):
        row = m[i] if i < m.shape[0] else np.zeros(m.shape[1], bool)
        e = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        runs = {(int(a), int(b)) for a, b in zip(e[::2], e[1::2])}
        for k in [k for k in open_ if k not in runs]:
            done.append((open_.pop(k), i, *k))
        for k in runs:
            open_.setdefault(k, i)
    if len(done) > limit:
        return None
    X, Y = lambda c: r.o[0] + c * RES, lambda q: r.o[1] + q * RES
    return [np.array([[X(a), Y(i0)], [X(b), Y(i0)], [X(b), Y(i1)], [X(a), Y(i1)]]) for i0, i1, a, b in done]


def op_close_room(p, rng, info):
    c = [(g, w, k) for g, w in walls(p).items() for k in w.gaps()]
    if not c:
        return False
    g, w, (i, a, b) = c[rng.integers(len(c))]
    iv = [list(x) for x in w.iv]
    iv[i:i + 2] = [[iv[i][0], iv[i + 1][1]]]
    Wall(w.u, w.off, iv, w.t).write(p, g)
    r = Raster(p)
    reach = r.reach(0.1)
    sealed = r.walk & ~reach
    area, floor = sealed.sum() * RES ** 2, r.walk.sum() * RES ** 2
    if not 5 < area < min(80, 0.08 * floor):
        return False                                                # another door exists, or too big to lose
    fill = rects_from_mask(sealed, r)
    if fill is None:
        return False
    p.obs += [dict(poly=q, kind="block", group=f"block_closed{len(info)}") for q in fill]
    p.pois = [q for q in p.pois if not r.at(sealed, q["c"])]
    info.append(f"close room behind {g} ({area:.0f} m2)")
    return True


def op_add_partition(p, rng, info):
    r = Raster(p)
    cells = np.argwhere(r.reach(MARGIN) & (r.clr > 1.4))
    if not len(cells):
        return False
    soft = np.zeros(r.shape, bool)
    for o in p.obs:
        if o["kind"] in ("shelf", "counter", "column"):
            r.poly(o["poly"], soft)
    for _ in range(20):
        c = r.xy(cells[rng.integers(len(cells))])
        ax = local_axis(p, c)
        u = ax if rng.random() < 0.5 else np.array([-ax[1], ax[0]])
        v = np.array([-u[1], u[0]])
        ends = []
        for sg in (-1, 1):
            s = 0.0
            while s < 14 and r.at(r.walk, c + u * sg * s):
                s += RES / 2
            ends.append(s)
        L = sum(ends)
        if not 4 < L < 14 or any(r.at(soft, c + u * sg * (s + 0.1)) for sg, s in zip((-1, 1), ends)):
            continue                                                # must run wall to wall, not into shelves
        a, b = c @ u - ends[0] - 0.1, c @ u + ends[1] + 0.1
        ss = np.linspace(a + 0.5, b - 0.5, 14)
        if any(np.mean([r.at(r.walk, u * x + v * (c @ v + d)) for x in ss]) < 0.8 for d in (-2.0, -1.2, -0.6, 0.6, 1.2, 2.0)):
            continue                                                # would leave a corridor too thin to use
        if np.hypot(*c) < 4 or any(abs((q["c"] - c) @ v) < 0.5 * max(q["r"], 0.6) and a < q["c"] @ u < b for q in p.pois):
            continue                                                # not through the entrance or a seating spot
        wd = rng.uniform(1.0, 1.5)
        s = rng.uniform(a + 0.6, b - 0.6 - wd)
        Wall(u, float(c @ v), [[a, s], [s + wd, b]], 0.3).write(p, f"wall_new{len(info)}")
        info.append(f"new {L:.0f} m partition with a doorway")
        return True
    return False


# ---------------------------------------------------------------- whole building

def op_new_door(p, rng):
    r = Raster(p)
    ext, _ = label(~r.shell, structure=EIGHT)
    ext = ext == ext[0, 0]                                          # real outdoors, not an atrium or light court
    rooms, _ = label((r.clr > 0.8) & r.reach(MARGIN))
    sizes = np.bincount(rooms.ravel()) * RES ** 2
    e = np.roll(p.outline, -1, 0) - p.outline
    L = np.hypot(*e.T)
    ok = np.flatnonzero(L > 3.0)
    for _ in range(40):
        k = rng.choice(ok, p=L[ok] / L[ok].sum())
        u = e[k] / L[k]
        c = p.outline[k] + u * rng.uniform(1.3, L[k] - 1.3)
        for nrm in (np.array([-u[1], u[0]]), np.array([u[1], -u[0]])):
            if np.hypot(*c) < 6 or not r.at(ext, c - nrm * 0.6) or not r.at(ext, c - nrm * 1.5):
                continue
            if min(r.at(r.clr, c + nrm * d) for d in (0.6, 1.0, 1.6)) < 0.5:
                continue
            if not all(r.at(r.walk, c + nrm * y + u * x) for x in (-0.5, 0.0, 0.5) for y in np.arange(0.12, 0.61, 0.06)):
                continue
            room = r.at(rooms, c + nrm * 1.6)
            if not room or sizes[room] < 0.12 * sizes[1:].sum():
                continue                                            # must open into one of the main spaces
            R = np.array([[nrm[1], -nrm[0]], [nrm[0], nrm[1]]])     # sends nrm to +y
            p.map(lambda a: (a - c) @ R.T)
            return f"new entrance {np.hypot(*c):.0f} m from the old one"
    return None


INTERIOR = [(op_drop_rows, 1.0), (op_add_rows, 1.0), (op_shift_shelves, 1.0), (op_turn_shelves, 1.2), (op_repitch, 1.0), (op_cross_aisle, 0.8),
            (op_shelves_to_seating, 0.7), (op_new_shelves, 1.0), (op_move_doorway, 1.2), (op_remove_partition, 1.0), (op_close_room, 1.0), (op_add_partition, 1.2)]


def attempt(parent, rng, stats=None):
    p, info = parent.copy(), []
    base_aisle = {g: b.min_aisle() for g, b in blocks(parent).items()}
    want, tries, used = int(rng.integers(2, 5)), 0, set()
    w = np.array([x[1] for x in INTERIOR])
    while len(info) < want and tries < 25:
        tries += 1
        f = INTERIOR[rng.choice(len(INTERIOR), p=w / w.sum())][0]
        if f in used:
            continue
        q, qi = p.copy(), list(info)
        if f(q, rng, qi):
            # an aisle stop that landed on a pillar is dropped; anything else unreachable undoes the edit
            r = Raster(q)
            r2 = r.reach(MARGIN)
            q.pois = [x for x in q.pois if "group" not in x or r.at(r2, x["c"])]
            bad = problems(q, r)
            if not bad:
                p, info = q, qi
                used.add(f)
            if stats is not None:
                stats.setdefault(f.__name__, [0, 0])[0 if not bad else 1] += 1
    if len(info) < 2:
        return None, "could not fit two interior edits"
    if rng.random() < 0.5:
        p.map(lambda a: a * [-1, 1])
        info.append("mirror")
    sx = sy = 1.0
    if rng.random() < 0.7:
        sx, sy = rng.uniform(0.85, 1.15, 2)
        p.map(lambda a: a * [sx, sy], math.sqrt(sx * sy))
        info.append(f"stretch {sx:.2f} x {sy:.2f}")
    if rng.random() < 0.5:
        s = op_new_door(p, rng)
        if s:
            info.append(s)
    # POIs
    r = Raster(p)
    r2 = r.reach(MARGIN)
    keep = [q for q in p.pois if "group" in q or rng.random() > 0.15]
    if sum("group" not in q for q in keep) >= 4:
        p.pois = keep
    for q in p.pois:
        q["w"] *= float(np.exp(rng.normal(0, 0.4)))
        q["d"] = [x * float(rng.uniform(0.8, 1.25)) for x in q["d"]]
        if "group" not in q:
            c = q["c"] + rng.normal(0, 0.3, 2)
            q["c"] = c if r.at(r2, c) else q["c"]
    # checks
    r = Raster(p)
    bad = problems(p, r)
    if bad:
        return None, bad[0]
    ratio = r.walk.sum() / (Raster(parent).walk.sum() * sx * sy)
    if not 0.6 < ratio < 1.4:
        return None, "floor area changed too much"
    p.touched = set()
    for g, b in blocks(p).items():
        if b.min_aisle() < min(MIN_AISLE, 0.9 * base_aisle.get(g, 9.0)) - 0.02:
            return None, "aisle too narrow"
    return (p, info, float(ratio)), None


def make(pid, n, out=OUT, seed=0, stats=None, log=print):
    parent, doc = load(pid)
    assert not problems(parent), (pid, problems(parent))
    out.mkdir(exist_ok=True)
    made, k, rejects, kept = 0, 0, {}, [Raster(parent).walk]
    while made < n and k < 40 * n:
        rng = np.random.default_rng([seed, int(pid), k])
        res, why = attempt(parent, rng, stats)
        if res is not None:
            walk = Raster(res[0]).walk
            if any(w.shape == walk.shape and (w != walk).sum() < 0.01 * (w | walk).sum() for w in kept):
                res, why = None, "near-duplicate"
            else:
                kept.append(walk)
        if res is None:
            why = "POI unreachable" if why.startswith("POI") else why
            rejects[why] = rejects.get(why, 0) + 1
        else:
            p, info, ratio = res
            made += 1
            save(p, out / f"{pid}_v{made:03d}.json", doc, dict(parent=pid, seed=[seed, int(pid), k], changes=info, floor_area_ratio=round(ratio, 3)))
            log(f"{pid}_v{made:03d}: " + "; ".join(info))
        k += 1
    log(f"{pid}: made {made}/{n}, rejected {k - made} {rejects if rejects else ''}")
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", nargs="+", default=["train"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    a = ap.parse_args()
    ids = TRAIN if a.parents == ["train"] else a.parents
    for pid in ids:
        if pid in TEST + VAL:
            print(f"{pid}: held out for {'test' if pid in TEST else 'validation'}, skipping")
        else:
            make(pid, a.n, a.out, a.seed)
