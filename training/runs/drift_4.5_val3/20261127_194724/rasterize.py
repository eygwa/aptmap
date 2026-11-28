"""Turn simulated (or real) traces into model inputs.

Everything here works in the door frame (door at 0,0, +y into the building), in meters.
Used from testbench notebooks with `from rasterize import *`; it lives in a .py file so
DataLoader workers can import it (macOS can't hand notebook-defined functions to workers).
"""
import pathlib

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

RES = 0.2          # meters per pixel for the model
CROP = 256         # pixels per side (51.2 m)
STILL = 0.2        # m/s; slower than this counts as standing still

def add_drift(raw, rng, err_10min=2):
    raw = raw.astype(float)
    steps = rng.normal(0.0, err_10min / np.sqrt(6000), size=(len(raw) - 1, 2))  # 10 Hz
    still = np.all(np.diff(raw, axis=0) == 0, axis=1)
    steps[still] = 0
    return raw + np.vstack(([0.0, 0.0], np.cumsum(steps, axis=0)))

def to_cells(pts, origin, shape, res=RES):
    """meters -> (row, col); also returns which points landed on the canvas"""
    r = np.floor((pts[:, 1] - origin[1]) / res).astype(np.int64)
    c = np.floor((pts[:, 0] - origin[0]) / res).astype(np.int64)
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    return r, c, ok

def rasterize_x(traces, origin, shape, hz=10):
    """list of (T,2) traces in meters -> (5, H, W) float32 input
       0 traffic   log(1 + distinct traces per cell)
       1 coverage  1 where any trace touched
       2 cos 2θ    mean over moving samples (axis of travel, ignores direction)
       3 sin 2θ
       4 dwell     log(1 + seconds standing still)"""
    H, W = shape
    n = H * W
    traffic = np.zeros(n)
    dir_sum = np.zeros((2, n))
    moving_n = np.zeros(n)
    still_n = np.zeros(n)

    for tr in traces:
        r, c, ok = to_cells(tr, origin, shape)
        cell = r * W + c

        # traffic: each trace counts once per cell
        traffic[np.unique(cell[ok])] += 1

        # per-step velocity, assigned to the cell the step starts in
        d = np.diff(tr, axis=0)
        speed = np.hypot(d[:, 0], d[:, 1]) * hz
        cs, oks = cell[:-1], ok[:-1]

        mv = oks & (speed >= STILL)
        dx, dy = d[mv, 0], d[mv, 1]
        n2 = dx * dx + dy * dy
        dir_sum[0] += np.bincount(cs[mv], weights=(dx * dx - dy * dy) / n2, minlength=n)  # cos 2θ
        dir_sum[1] += np.bincount(cs[mv], weights=2 * dx * dy / n2, minlength=n)          # sin 2θ
        moving_n += np.bincount(cs[mv], minlength=n)

        st = oks & (speed < STILL)
        still_n += np.bincount(cs[st], minlength=n)

    direction = dir_sum / np.maximum(moving_n, 1)
    X = np.stack([
        np.log1p(traffic),
        (traffic > 0).astype(float),
        direction[0],
        direction[1],
        np.log1p(still_n / hz),
    ]).reshape(5, H, W)
    return X.astype(np.float32)

def label_from(walkable):
    """0.1 m walkable grid -> 0.2 m; a pixel is walkable if any of its 4 sub-cells is"""
    H, W = walkable.shape[0] // 2, walkable.shape[1] // 2
    return walkable[:2 * H, :2 * W].reshape(H, 2, W, 2).any(axis=(1, 3))

def loss_mask(traces, origin, shape, radius=2.5):
    """1 within `radius` meters of any (raw) trace"""
    seen = np.zeros(shape, bool)
    for tr in traces:
        r, c, ok = to_cells(tr, origin, shape)
        seen[r[ok], c[ok]] = True
    return distance_transform_edt(~seen) * RES <= radius

def crop(arrs, center, size=CROP):
    """same size x size window from each array (last two dims), zero padded at edges"""
    out = []
    r0, c0 = center[0] - size // 2, center[1] - size // 2
    for a in arrs:
        H, W = a.shape[-2:]
        o = np.zeros(a.shape[:-2] + (size, size), a.dtype)
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + size, H), min(c0 + size, W)
        if rs < re and cs < ce:
            o[..., rs - r0:re - r0, cs - c0:ce - c0] = a[..., rs:re, cs:ce]
        out.append(o)
    return out

def make_example(z, rng, k=None, err=None, flip=None):
    """one training example from one loaded .npz -> X (5,256,256), Y (1,256,256), M (1,256,256)"""
    raw_all = z["raw"]
    traces = np.split(raw_all, np.cumsum(z["lengths"])[:-1])
    k = k if k is not None else int(rng.integers(5, len(traces) + 1))
    pick = rng.choice(len(traces), size=k, replace=False)
    raw = [traces[i] for i in pick]
    err = err if err is not None else rng.uniform(1, 4)
    drifted = [add_drift(t, rng, err) for t in raw]

    Y = label_from(z["walkable"])
    origin, shape = z["origin"], Y.shape
    X = rasterize_x(drifted, origin, shape)
    M = loss_mask(raw, origin, shape)

    # center the crop on a random point someone actually walked
    t = raw[rng.integers(len(raw))]
    r, c, ok = to_cells(t[rng.integers(len(t))][None], origin, shape)
    X, Y, M = crop([X, Y[None].astype(np.float32), M[None].astype(np.float32)], (r[0], c[0]))

    if flip if flip is not None else rng.uniform() < .5:   # mirror left-right
        X, Y, M = X[..., ::-1].copy(), Y[..., ::-1].copy(), M[..., ::-1].copy()
        X[3] *= -1                                          # sin 2θ flips sign
    return X, Y, M


# ---------- PyTorch side ----------

TEST = {"16", "18"}   # parents held out for the final numbers
VAL = {"05", "12"}    # parents used to pick checkpoints/settings

def split_paths(folder="./sim_traces", val=VAL, test=TEST):
    """train / val / test file lists, split by parent building (first two characters of the name).
    A held-out parent takes its variants with it, so nothing from it leaks into train."""
    out = {"train": [], "val": [], "test": []}
    for p in sorted(pathlib.Path(folder).glob("*.npz")):
        parent = p.stem[:2]
        out["test" if parent in test else "val" if parent in val else "train"].append(p)
    return out

def load_npz(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}

class TraceDataset(torch.utils.data.Dataset):
    """Each item is a fresh random example: random plan subset, drift, crop, mirror.

    train=True: new randomness every time (augmentation).
    train=False: item i is always the same example, so val scores are comparable between epochs.
    """
    def __init__(self, paths, per_plan=4, train=True, seed=0, **example_kw):
        self.paths = list(paths)
        self.per_plan = per_plan          # examples per plan per epoch
        self.train = train
        self.seed = seed
        self.example_kw = example_kw      # passed to make_example, e.g. k=20, err=2

    def __len__(self):
        return len(self.paths) * self.per_plan

    def __getitem__(self, i):
        path = self.paths[i % len(self.paths)]
        rng = np.random.default_rng() if self.train else np.random.default_rng([self.seed, i])
        X, Y, M = make_example(load_npz(path), rng, **self.example_kw)
        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)
