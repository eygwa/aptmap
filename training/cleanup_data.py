"""Stage-2 (wallgan) data: turn aptgan-style maps back into clean floor plans.

Two banks of precomputed 256x256 crops, same layout on disk:
    banks/aptgan_<tag>/<split>/<plan>.npz   real aptgan output on simulated traces
    banks/corrupt/<split>/<plan>.npz        clean label pushed through corrupt()

Each .npz holds n crops of uint8 arrays:
    inp      stage-2 input map, p * 255 (aptgan probability or corrupted label)
    traffic  log1p(distinct traces) * 50, from the drifted traces
    y        clean walkable label (0/1)
    m        loss mask (0/1): within 2.5 m of a raw trace

Training reads them all into memory and picks ONE source per batch (MixedBatchSampler).
Val should only ever use real aptgan output on val plans at the target drift (err 3).
"""
import pathlib
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label as cc_label, distance_transform_edt, map_coordinates
from torch.utils.data import Dataset, DataLoader, Sampler

from rasterize import make_example, load_npz

# stage-2 inputs. The bank mask "m" is built from RAW (pre-drift) traces: fine as a loss weight,
# but as a wallgan INPUT it leaks true positions (test: honest drifted mask in -> wallgan 0.448 < aptgan 0.512).
# Default is aptgan probability only; ("inp", "m", "traffic") reproduces the leaky wallgan ep19 setup.
WALL_INPUTS = ("inp",)
LEAKY_INPUTS = ("inp", "m", "traffic")
TRAFFIC_SCALE = 50.0     # log1p(traffic) * 50 fits uint8 up to ~160 traces per cell


# ---------------------------------------------------------------- corruption
def smooth_noise(shape, rng, sigma):
    """low-frequency noise in roughly [-1, 1]"""
    n = gaussian_filter(rng.standard_normal(shape), sigma)
    return n / (np.abs(n).max() + 1e-8)


def corrupt(Y, M, rng, strength=None):
    """clean walkable map Y (H,W in {0,1}) + loss mask M -> fake 'aptgan output' in [0,1]
       inside the mask: lost obstacles, broken + wobbly walls, heavy blur, low confidence
       outside the mask: what stage 1 does where it has no evidence (halo fading to dark, sometimes grey)"""
    if strength is None:                           # 1.5-2.75 brackets real aptgan output (~2.25)
        strength = rng.uniform(1.5, 2.75)
    Y, M = Y.astype(bool), M.astype(bool)
    H, W = Y.shape
    wall = ~Y & M                                  # only walls the traces could have seen
    p = Y.astype(float)

    # 1. small obstacles / thin partitions vanish
    lab, n = cc_label(wall)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        drop = (sizes < rng.uniform(30, 300) * strength) & (rng.uniform(size=n) < 0.8)
        p[np.isin(lab, np.flatnonzero(drop) + 1)] = 1.0

    # 2. gaps punched in the remaining walls
    wr, wc = np.nonzero(p < 0.5)
    if len(wr):
        rr, cc = np.mgrid[:H, :W]
        for j in rng.choice(len(wr), size=int(rng.integers(4, 15) * strength)):
            p[(rr - wr[j]) ** 2 + (cc - wc[j]) ** 2 < rng.uniform(2, 8) ** 2] = 1.0

    # 3. false walls: dark strokes through walkable space (stage 1 hallucinates these)
    for _ in range(int(rng.integers(1, 7) * strength)):
        r0, c0 = rng.integers(0, H), rng.integers(0, W)
        L, w = int(rng.uniform(10, 60)), int(rng.integers(2, 5))
        if rng.uniform() < 0.5:
            p[r0:r0 + w, c0:c0 + L] = np.minimum(p[r0:r0 + w, c0:c0 + L], rng.uniform(0, 0.4))
        else:
            p[r0:r0 + L, c0:c0 + w] = np.minimum(p[r0:r0 + L, c0:c0 + w], rng.uniform(0, 0.4))

    # 4. wobble: smooth random warp, like boundaries smeared by drift (2-5 px)
    amp = rng.uniform(2, 5) * strength
    dr, dc = (amp * smooth_noise((H, W), rng, 16) for _ in range(2))
    p = map_coordinates(p, [np.arange(H)[:, None] + dr, np.arange(W)[None] + dc], order=1, mode="nearest")

    # 5. heavy blur + squash toward 0.5 (stage 1 is never confident about walls)
    p = gaussian_filter(p, rng.uniform(2.0, 4.0) * strength)
    p = 0.5 + (p - 0.5) * rng.uniform(0.6, 0.95)

    # 6. blotchy low-frequency error (dim patches where traffic was thin), barely any speckle
    p += 0.3 * strength * smooth_noise(p.shape, rng, rng.uniform(6, 14))
    p += 0.02 * rng.standard_normal(p.shape)

    # 7. outside the mask: stage 1 is unsupervised there
    d = distance_transform_edt(~M)                 # px from the mask edge
    kind = rng.choice(["halo", "dark", "flat"], p=[0.6, 0.3, 0.1])
    if kind == "halo":                             # walkable bleeds outward 1-4 m, then fades to dark
        out = np.clip(1 - d / rng.uniform(5, 20), 0, 1) * rng.uniform(0.6, 1.0) * gaussian_filter(Y.astype(float), 6) * 1.5
    elif kind == "dark":
        out = np.full(p.shape, rng.uniform(0.0, 0.15))
    else:                                          # the "pure white/grey" failure (pre-GAN checkpoints)
        out = np.full(p.shape, rng.uniform(0.4, 0.75))
    out += 0.08 * smooth_noise(p.shape, rng, 8)
    blend = np.clip(d / 3, 0, 1)                   # soft 3 px seam at the mask edge
    p = (1 - blend) * p + blend * out

    # 8. aptgan's own artifact: horizontal stripes along the bottom rows of the crop
    if rng.uniform() < 0.5:
        n_rows = int(rng.integers(6, 20))
        p[:n_rows:2] = np.maximum(p[:n_rows:2], rng.uniform(0.6, 1.0))
    return np.clip(p, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- building banks
def _u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


class CropSource(Dataset):
    """item i = crop i % per_file of plan i // per_file; deterministic per (seed, i).
       Runs in DataLoader workers: rasterizing + corrupt() are the slow CPU parts."""
    def __init__(self, paths, per_file, err, seed, with_corrupt):
        self.paths, self.per_file, self.err, self.seed = list(paths), per_file, err, seed
        self.with_corrupt = with_corrupt

    def __len__(self):
        return len(self.paths) * self.per_file

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        err = rng.uniform(*self.err) if isinstance(self.err, (tuple, list)) else self.err
        X, Y, M = make_example(load_npz(self.paths[i // self.per_file]), rng, err=err)
        C = corrupt(Y[0], M[0], rng) if self.with_corrupt else np.zeros(Y.shape[1:], np.float32)
        return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M), torch.from_numpy(C)


@torch.no_grad()
def build_bank(paths, split, aptgan=None, tag=None, root="./banks", per_file=20, err=(4, 6),
               with_corrupt=True, seed=0, workers=6, batch_size=16, device="mps"):
    """precompute crops for every plan in `paths`.
       aptgan: a loaded Generator (or None to skip) -> root/aptgan_<tag>/<split>/
       with_corrupt=True                           -> root/corrupt/<split>/
       Both banks come from the SAME crops, so one call builds them paired."""
    root = pathlib.Path(root)
    outs = {}
    if aptgan is not None:
        outs["aptgan"] = root / f"aptgan_{tag}" / split
        aptgan.eval()
    if with_corrupt:
        outs["corrupt"] = root / "corrupt" / split
    for d in outs.values():
        d.mkdir(parents=True, exist_ok=True)

    src = CropSource(paths, per_file, err, seed, with_corrupt)
    dl = DataLoader(src, batch_size=batch_size, shuffle=False, num_workers=workers, timeout=600)
    buf = {k: [] for k in ("inp_aptgan", "inp_corrupt", "traffic", "y", "m")}
    i, t0 = 0, time.time()

    for X, Y, M, C in dl:
        if aptgan is not None:
            buf["inp_aptgan"] += list(_u8(255 * torch.sigmoid(aptgan(X.to(device)))[:, 0].cpu().numpy()))
        buf["inp_corrupt"] += list(_u8(255 * C.numpy()))
        buf["traffic"] += list(_u8(TRAFFIC_SCALE * X[:, 0].numpy()))
        buf["y"] += list(Y[:, 0].numpy().astype(np.uint8))
        buf["m"] += list(M[:, 0].numpy().astype(np.uint8))

        while len(buf["y"]) >= per_file:            # a whole plan is ready -> write it
            stem = src.paths[i].stem
            take = {k: np.stack(v[:per_file]) for k, v in buf.items() if v}
            for k in buf:
                buf[k] = buf[k][per_file:]
            common = dict(traffic=take["traffic"], y=take["y"], m=take["m"])
            if "aptgan" in outs:
                np.savez_compressed(outs["aptgan"] / f"{stem}.npz", inp=take["inp_aptgan"], **common)
            if "corrupt" in outs:
                np.savez_compressed(outs["corrupt"] / f"{stem}.npz", inp=take["inp_corrupt"], **common)
            i += 1
            if i % 20 == 0 or i == len(src.paths):
                print(f"  {split}: {i}/{len(src.paths)} plans  ({time.time() - t0:.0f}s)", flush=True)
    return outs


# ---------------------------------------------------------------- training on banks
class BankDataset(Dataset):
    """all crops of several banks in memory; item key = (source_name, index).
       x = (inp, mask, traffic) as 3 channels in [0, 1]-ish; y, m as (1,H,W)."""
    def __init__(self, folders, augment=True, inputs=WALL_INPUTS):
        self.augment, self.inputs = augment, tuple(inputs)
        self.data = {}
        for name, folder in folders.items():
            files = sorted(pathlib.Path(folder).glob("*.npz"))
            if not files:
                raise FileNotFoundError(f"no .npz in {folder}")
            parts = [np.load(f) for f in files]
            self.data[name] = {k: np.concatenate([p[k] for p in parts]) for k in ("inp", "traffic", "y", "m")}
            self.data[name]["plan"] = np.concatenate([[f.stem] * len(p["y"]) for f, p in zip(files, parts)])

    def sizes(self):
        return {name: len(d["y"]) for name, d in self.data.items()}

    def __len__(self):
        return sum(self.sizes().values())

    def __getitem__(self, key):
        name, i = key
        d = self.data[name]
        chan = {"inp": lambda: d["inp"][i] / 255.0, "m": lambda: d["m"][i].astype(np.float64),
                "traffic": lambda: d["traffic"][i] / TRAFFIC_SCALE}
        x = np.stack([chan[c]() for c in self.inputs])
        y, m = d["y"][i][None].astype(np.float64), d["m"][i][None].astype(np.float64)
        if self.augment:                               # no direction channels here, so any flip/rot is safe
            k = np.random.randint(4)
            x, y, m = (np.rot90(a, k, axes=(1, 2)) for a in (x, y, m))
            if np.random.rand() < 0.5:
                x, y, m = (a[..., ::-1] for a in (x, y, m))
        return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in (x, y, m))


class MixedBatchSampler(Sampler):
    """every batch comes from ONE source, chosen with probability `weights[name]`."""
    def __init__(self, sizes, weights, batch_size, n_batches, seed=None):
        self.names = list(sizes)
        self.sizes, self.batch_size, self.n_batches = sizes, batch_size, n_batches
        w = np.array([weights.get(n, 0.0) for n in self.names], float)
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            name = self.names[self.rng.choice(len(self.names), p=self.p)]
            for_batch = self.rng.choice(self.sizes[name], size=self.batch_size, replace=False)
            yield [(name, int(i)) for i in for_batch]


def bank_loader(folders, weights, batch_size=8, n_batches=500, augment=True, seed=None, inputs=WALL_INPUTS):
    """train: bank_loader({"aptgan": ..., "corrupt": ...}, {"aptgan": .7, "corrupt": .3})"""
    ds = BankDataset(folders, augment=augment, inputs=inputs)
    sampler = MixedBatchSampler(ds.sizes(), weights, batch_size, n_batches, seed)
    return DataLoader(ds, batch_sampler=sampler, num_workers=0)   # data is in memory: workers not needed


def val_loader(folder, batch_size=8, inputs=WALL_INPUTS):
    """fixed order, no augmentation, single source: real aptgan output on val plans"""
    ds = BankDataset({"val": folder}, augment=False, inputs=inputs)
    keys = [("val", i) for i in range(ds.sizes()["val"])]
    batches = [keys[j:j + batch_size] for j in range(0, len(keys), batch_size)]
    return DataLoader(ds, batch_sampler=batches, num_workers=0)


# ---------------------------------------------------------------- validation on banks
@torch.no_grad()
def validate_bank(gen, val_dl, device, thresh=0.5, baseline=False):
    """walkable / wall IoU inside the mask, pooled per parent building, mIoU averaged over parents.
       baseline=True ignores gen and scores the input map itself (the 'do nothing' score to beat)."""
    plans = val_dl.dataset.data["val"]["plan"]
    counts = {}                                    # parent -> [walk_inter, walk_union, wall_inter, wall_union]
    bce_sum, n_batches, i = 0.0, 0, 0
    if not baseline:
        gen.eval()
    for x, y, m in val_dl:
        x, y, m = x.to(device), y.to(device), m.to(device)
        if baseline:
            prob = x[:, :1]
            logits = torch.logit(prob.clamp(1e-4, 1 - 1e-4))
        else:
            logits = gen(x)
            prob = torch.sigmoid(logits)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        bce_sum += ((bce * m).sum() / m.sum().clamp(min=1)).item()
        n_batches += 1
        p, t, k = prob > thresh, y.bool(), m.bool()
        for b in range(x.shape[0]):
            pb, tb, kb = p[b], t[b], k[b]
            c = counts.setdefault(plans[i][:2], np.zeros(4))
            c += [(pb & tb & kb).sum().item(), ((pb | tb) & kb).sum().item(),
                  (~pb & ~tb & kb).sum().item(), ((~pb | ~tb) & kb).sum().item()]
            i += 1
    out = {"val_bce": bce_sum / n_batches}
    per_parent = []
    for parent in sorted(counts):
        wi, wu, ai, au = counts[parent]
        out[f"walk_{parent}"], out[f"wall_{parent}"] = float(wi / max(wu, 1)), float(ai / max(au, 1))
        per_parent.append((out[f"walk_{parent}"] + out[f"wall_{parent}"]) / 2)
    out["val_miou"] = float(np.mean(per_parent))
    if not baseline:
        gen.train()
    return out


@torch.no_grad()
def save_samples_bank(gen, val_ds, device, path=None, idxs=(0, 44, 88, 132), outline=True):
    """input map | prediction | label per row (mask in red). path=None shows it inline."""
    import matplotlib.pyplot as plt
    gen.eval()
    fig, axs = plt.subplots(len(idxs), 3, figsize=(9, 3 * len(idxs)), squeeze=False)
    plans = val_ds.data["val"]["plan"]
    for r, i in enumerate(idxs):
        x, y, m = val_ds[("val", i)]
        prob = torch.sigmoid(gen(x[None].to(device)))[0, 0].cpu().numpy()
        for c, (img, title) in enumerate([(x[0], f"{plans[i]}  input"), (prob, "prediction"), (y[0], "label")]):
            ax = axs[r, c]
            ax.imshow(np.asarray(img), origin="lower", cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            if outline:
                ax.contour(m[0].numpy(), levels=[0.5], colors="red", linewidths=0.6, origin="lower")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    if path is None:
        plt.show()
    else:
        fig.savefig(path, dpi=70)
        plt.close(fig)
    gen.train()


# ---------------------------------------------------------------- full pipeline: traces -> aptgan -> wallgan
def wall_input(apt_prob, m, traffic, n_in=3):
    """stack stage-2 input exactly like the banks.
       n_in=1: aptgan prob only (honest).  n_in=3: (aptgan prob, RAW mask, traffic), the leaky ep19 setup"""
    if n_in == 1:
        return apt_prob
    traffic = torch.round(traffic * TRAFFIC_SCALE).clamp(0, 255) / TRAFFIC_SCALE   # same uint8 rounding as banks
    return torch.cat([apt_prob, m, traffic], dim=1)


@torch.no_grad()
def run_pipeline(aptgan, walls, X, M, device="mps"):
    """X: (B,5,H,W) traces, M: (B,1,H,W) -> {"aptgan": prob, <wall name>: prob, ...} on cpu"""
    X, M = X.to(device), M.to(device)
    apt = torch.sigmoid(aptgan(X))
    out = {"aptgan": apt.cpu()}
    for name, g in walls.items():
        n_in = getattr(g, "in_ch", None) or g.stem[0].in_channels
        out[name] = torch.sigmoid(_fit(g, wall_input(apt, M, X[:, :1], n_in=n_in))).cpu()
    return out


def _fit(g, x):
    """zero-pad x to the side lengths g needs (U-Net: multiples of 256), run g, crop back"""
    mult = getattr(g, "multiple", 4)
    H, W = x.shape[-2:]
    ph, pw = (-H) % mult, (-W) % mult
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph))
    return g(x)[..., :H, :W]


def iou_counts(prob, y, m, thresh=0.5):
    """per-example [walk_inter, walk_union, wall_inter, wall_union] inside the mask"""
    p, t, k = prob > thresh, y.bool(), m.bool()
    return torch.stack([(p & t & k).sum((1, 2, 3)), ((p | t) & k).sum((1, 2, 3)),
                        (~p & ~t & k).sum((1, 2, 3)), ((~p | ~t) & k).sum((1, 2, 3))], 1).double().numpy()


@torch.no_grad()
def eval_pipeline(aptgan, walls, paths, test_errs=(0, 3, 5, 10), threshs=(0.5,), per_plan=4, seed=0,
                  workers=6, device="mps"):
    """same val examples for every model at each drift level; one row per (model, test_err, thresh):
       walk/wall IoU pooled per parent building, mIoU = mean over parents of (walk + wall) / 2.
       A pixel counts as walkable when p > thresh, so a HIGHER thresh keeps MORE walls."""
    from rasterize import TraceDataset
    import pandas as pd
    aptgan.eval(); [g.eval() for g in walls.values()]
    rows = []
    for te in test_errs:
        t0 = time.time()
        ds = TraceDataset(paths, per_plan=per_plan, train=False, seed=seed, err=te)
        dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=workers, timeout=600)
        parents = [ds.paths[i % len(ds.paths)].stem[:2] for i in range(len(ds))]
        counts, i = {}, 0
        for X, Y, M in dl:
            outs = run_pipeline(aptgan, walls, X, M, device)
            for name, prob in outs.items():
                for th in threshs:
                    c = iou_counts(prob, Y, M, th)
                    for b in range(len(c)):
                        per = counts.setdefault((name, th), {})
                        per[parents[i + b]] = per.get(parents[i + b], np.zeros(4)) + c[b]
            i += len(X)
        for (name, th), per in counts.items():
            walk = {p: c[0] / max(c[1], 1) for p, c in per.items()}
            wall = {p: c[2] / max(c[3], 1) for p, c in per.items()}
            rows.append(dict(model=name, test_err=te, thresh=th,
                             miou=np.mean([(walk[p] + wall[p]) / 2 for p in per]),
                             wall=np.mean(list(wall.values())), walk=np.mean(list(walk.values()))))
        print(f"test err {te}: done in {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


UNKNOWN = np.array([0.25, 0.32, 0.45])     # slate blue: outside the mask, no trace evidence


@torch.no_grad()
def render_pipeline(aptgan, walls, paths, test_err=3, idxs=(0, 11, 22, 33), per_plan=4, seed=0,
                    thresh=None, outline=True, masked=True, device="mps"):
    """one row per example: traffic | aptgan | each wallgan [| wallgan inside mask] | label
       masked=True adds, right of each wallgan, the same map with everything outside the mask
       painted slate blue (that area is untrained: never trust it). thresh: hard decision, p > thresh = walkable"""
    import matplotlib.pyplot as plt
    from rasterize import TraceDataset
    ds = TraceDataset(paths, per_plan=per_plan, train=False, seed=seed, err=test_err)
    cols = ["traffic", "aptgan"]
    for name in walls:
        cols += [name] + ([f"{name}  (in mask)"] if masked else [])
    cols += ["label"]
    fig, axs = plt.subplots(len(idxs), len(cols), figsize=(3 * len(cols), 3 * len(idxs)), squeeze=False)
    for r, i in enumerate(idxs):
        X, Y, M = ds[i]
        outs = run_pipeline(aptgan, walls, X[None], M[None], device)
        mk = M[0].numpy() > 0.5
        prep = lambda p: (p > thresh).astype(float) if thresh is not None else p
        imgs = [X[0].numpy(), prep(outs["aptgan"][0, 0].numpy())]
        for name in walls:
            p = prep(outs[name][0, 0].numpy())
            imgs.append(p)
            if masked:
                rgb = np.repeat(p[..., None], 3, axis=-1)
                rgb[~mk] = UNKNOWN
                imgs.append(rgb)
        imgs.append(Y[0].numpy())
        for c, (ax, img) in enumerate(zip(axs[r], imgs)):
            if c == 0:
                ax.imshow(img, origin="lower", interpolation="nearest", cmap="viridis")
            else:
                ax.imshow(img, origin="lower", interpolation="nearest", cmap="gray", vmin=0, vmax=1)
            if outline and img.ndim == 2:
                ax.contour(mk, levels=[0.5], colors="red", linewidths=0.6, origin="lower")
            ax.set_title(f"{ds.paths[i % len(ds.paths)].stem}  traffic" if c == 0 else cols[c], fontsize=9)
            ax.axis("off")
    plt.suptitle(f"test drift err_10min = {test_err}" + ("" if thresh is None else f", walkable if p > {thresh}"), y=1.0)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- whole-building (no crop) evaluation
def full_example(z, rng, err=3, k=None):
    """whole plan, no crop: X (5,H,W), Y (1,H,W), M (1,H,W), padded to a multiple of 4 for the generators.
       k=None uses every simulated commuter in the file."""
    from rasterize import add_drift, rasterize_x, label_from, loss_mask
    traces = np.split(z["raw"], np.cumsum(z["lengths"])[:-1])
    if k is not None:
        traces = [traces[i] for i in rng.choice(len(traces), size=min(k, len(traces)), replace=False)]
    Y = label_from(z["walkable"])
    origin, shape = z["origin"], Y.shape
    X = rasterize_x([add_drift(t, rng, err) for t in traces], origin, shape)
    M = loss_mask(traces, origin, shape)
    H, W = shape
    pad = ((0, (-H) % 4), (0, (-W) % 4))                   # zero padding, like crop() at the edges
    X = np.stack([np.pad(c, pad) for c in X])
    Y, M = np.pad(Y, pad)[None].astype(np.float32), np.pad(M, pad)[None].astype(np.float32)
    return X, Y, M


@torch.no_grad()
def eval_full(aptgan, walls, paths, err=3, k=None, threshs=(0.5, 0.6), seed=0, device="mps", keep=()):
    """whole-building eval: one row per (plan, model, thresh) with walk/wall IoU inside the mask.
       keep: plan stems whose full outputs are returned for rendering -> (df, {stem: (X, Y, M, outs)})"""
    import pandas as pd
    aptgan.eval(); [g.eval() for g in walls.values()]
    rows, kept = [], {}
    for j, p in enumerate(paths):
        rng = np.random.default_rng([seed, j])
        X, Y, M = (torch.from_numpy(a)[None] for a in full_example(load_npz(p), rng, err, k))
        outs = run_pipeline(aptgan, walls, X, M, device)
        for name, prob in outs.items():
            for th in threshs:
                wi, wu, ai, au = iou_counts(prob, Y, M, th)[0]
                rows.append(dict(plan=p.stem, parent=p.stem[:2], model=name, thresh=th,
                                 walk_i=wi, walk_u=wu, wall_i=ai, wall_u=au,
                                 walk=wi / max(wu, 1), wall=ai / max(au, 1)))
        if p.stem in keep:
            kept[p.stem] = (X[0], Y[0], M[0], {n: o[0, 0] for n, o in outs.items()})
    return pd.DataFrame(rows), kept


def summarize_full(df):
    """pool pixels per parent building, then average parents equally (same rule as val)"""
    g = df.groupby(["model", "thresh", "parent"])[["walk_i", "walk_u", "wall_i", "wall_u"]].sum()
    g["walk"], g["wall"] = g.walk_i / g.walk_u, g.wall_i / g.wall_u
    g["miou"] = (g.walk + g.wall) / 2
    per_parent = g[["walk", "wall", "miou"]].reset_index()
    overall = per_parent.groupby(["model", "thresh"])[["miou", "wall", "walk"]].mean()
    return overall, per_parent


def render_full(kept, thresh=None, masked=False, outline=False, path=None):
    """one row per kept plan: traffic | aptgan | each wallgan | label, whole map, no masking.
       masked=True adds the last model again with outside-the-walked-mask greyed out;
       outline=True draws the walked mask as a red contour"""
    import matplotlib.pyplot as plt
    stems = list(kept)
    names = list(kept[stems[0]][3])
    cols = ["traffic"] + names + ([f"{names[-1]}  (in mask)"] if masked else []) + ["label"]
    fig, axs = plt.subplots(len(stems), len(cols), figsize=(3.2 * len(cols), 3.2 * len(stems)), squeeze=False)
    for r, s in enumerate(stems):
        X, Y, M, outs = kept[s]
        mk = M[0].numpy() > 0.5
        prep = lambda a: (a > thresh).astype(float) if thresh is not None else a
        maps = [prep(outs[n].numpy()) for n in names]
        extra = []
        if masked:
            rgb = np.repeat(maps[-1][..., None], 3, axis=-1)
            rgb[~mk] = UNKNOWN
            extra = [rgb]
        imgs = [X[0].numpy()] + maps + extra + [Y[0].numpy()]
        for c, (ax, img) in enumerate(zip(axs[r], imgs)):
            ax.imshow(img, origin="lower", interpolation="nearest",
                      **({"cmap": "viridis"} if c == 0 else {} if img.ndim == 3 else {"cmap": "gray", "vmin": 0, "vmax": 1}))
            if outline and img.ndim == 2:
                ax.contour(mk, levels=[0.5], colors="red", linewidths=0.5, origin="lower")
            ax.set_title(f"{s}  traffic" if c == 0 else cols[c], fontsize=9)
            ax.axis("off")
    plt.suptitle("whole building, no crop, no mask" + ("" if thresh is None else f", walkable if p > {thresh}"), y=1.0)
    plt.tight_layout()
    if path is None:
        plt.show()
    else:
        fig.savefig(path, dpi=80, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------- bouncer hypothesis: same plans, different crowds
REGIONS = ("own", "union", "control", "new")


def _cond_example(path, seed, j, err, k=None):
    """X, Y, M for one condition's file. rng is reset per file, so the shared first 250 commuters
       get identical drift in every condition (each file is the control file + extra traces)."""
    rng = np.random.default_rng([seed, j])
    return tuple(torch.from_numpy(a)[None] for a in full_example(load_npz(path), rng, err, k))


@torch.no_grad()
def eval_conditions(aptgan, walls, folders, base="control", err=3, threshs=(0.6,), seed=0, device="mps", keep=()):
    """folders: {"control": dir, "experimental": dir, ...}, same plan stems in each.
       Each condition runs the pipeline on its OWN traces and mask (the mask is a wallgan input),
       then is scored inside four regions:
         own      the condition's own mask (what eval_full does; regions differ between conditions)
         union    union of every condition's mask  <- the fair, fixed region for comparisons
         control  the base condition's mask        (did extra traces help where we already had data?)
         new      union minus base mask            (area only the extra traces reached)
       -> (df, kept); df has one row per (plan, cond, model, thresh, region) with pixel counts + coverage."""
    import pandas as pd
    aptgan.eval(); [g.eval() for g in walls.values()]
    stems = sorted(p.stem for p in pathlib.Path(folders[base]).glob("*.npz"))
    rows, kept = [], {}
    for j, s in enumerate(stems):
        t0 = time.time()
        ex = {c: _cond_example(pathlib.Path(d) / f"{s}.npz", seed, j, err) for c, d in folders.items()}
        Y = ex[base][1]
        walk_px = Y.sum().item()
        union = torch.zeros_like(Y, dtype=torch.bool)
        for _, _, M in ex.values():
            union |= M.bool()
        base_m = ex[base][2].bool()
        region = {"union": union, "control": base_m, "new": union & ~base_m}
        outs_all = {}
        for c, (X, _, M) in ex.items():
            outs = run_pipeline(aptgan, walls, X, M, device)
            outs_all[c] = outs
            cov = (M.bool() & Y.bool()).sum().item() / max(walk_px, 1)        # share of walkable floor inside the mask
            for name, prob in outs.items():
                for th in threshs:
                    for rg in REGIONS:
                        m = M if rg == "own" else region[rg].float()
                        wi, wu, ai, au = iou_counts(prob, Y, m, th)[0]
                        rows.append(dict(plan=s, parent=s[:2], cond=c, model=name, thresh=th, region=rg,
                                         walk_i=wi, walk_u=wu, wall_i=ai, wall_u=au, coverage=cov,
                                         region_px=m.sum().item()))
        if s in keep:
            kept[s] = dict(Y=Y[0, 0], union=union[0, 0], base=base_m[0, 0],
                           X={c: e[0][0, 0] for c, e in ex.items()},
                           M={c: e[2][0, 0].bool() for c, e in ex.items()},
                           out={c: {n: o[0, 0] for n, o in outs_all[c].items()} for c in ex})
        print(f"{s}: {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), kept


def summarize_conditions(df, model="wallgan", thresh=0.6):
    """pool pixels per parent, average parents equally -> one row per (region, cond):
       miou / wall / walk, plus mean coverage (share of walkable floor inside the condition's mask)"""
    d = df[(df.model == model) & (df.thresh == thresh)]
    g = d.groupby(["region", "cond", "parent"])[["walk_i", "walk_u", "wall_i", "wall_u"]].sum()
    g["walk"], g["wall"] = g.walk_i / g.walk_u, g.wall_i / g.wall_u
    g["miou"] = (g.walk + g.wall) / 2
    cov = d[d.region == "own"].groupby(["cond", "parent"]).coverage.mean()
    per_parent = g[["miou", "wall", "walk"]].reset_index()
    per_parent["coverage"] = [cov[(c, p)] for c, p in zip(per_parent.cond, per_parent.parent)]
    overall = per_parent.groupby(["region", "cond"])[["miou", "wall", "walk", "coverage"]].mean()
    return overall.reindex(list(REGIONS), level=0), per_parent


def paired_deltas(df, a, b="control", model="wallgan", thresh=0.6, region="union"):
    """per plan: cond a minus cond b (same plan, same commuters, same drift) -> DataFrame + share of plans improved"""
    d = df[(df.model == model) & (df.thresh == thresh) & (df.region == region)].copy()
    d["wall"] = d.wall_i / d.wall_u.clip(lower=1)
    d["walk"] = d.walk_i / d.walk_u.clip(lower=1)
    d["miou"] = (d.wall + d.walk) / 2
    w = d.pivot(index="plan", columns="cond", values=["miou", "wall", "coverage"])
    out = (w.xs(a, axis=1, level=1) - w.xs(b, axis=1, level=1))
    out["parent"] = out.index.str[:2]
    return out


def render_conditions(kept, model="wallgan", thresh=0.6, base="control", masked="own", outline=False, path=None):
    """one row per kept plan:
       traffic per condition | per condition: model output [, same output masked] | label
       masked="own"    adds, next to each map, the same map painted slate blue outside THAT condition's
                       own walked mask (control is masked by control traffic, experimental by experimental)
       masked="union"  same, but every condition is masked by the union of all walked masks
       masked=None     raw maps only
       outline=True    draws red = base walked mask, cyan = union of walked masks"""
    import matplotlib.pyplot as plt
    stems = list(kept)
    conds = list(kept[stems[0]]["out"])
    cols = [f"{c} traffic" for c in conds]
    for c in conds:
        cols += [f"{c}  {model}"] + ([f"{c}  ({masked} mask)"] if masked else [])
    cols += ["label"]
    fig, axs = plt.subplots(len(stems), len(cols), figsize=(3.2 * len(cols), 3.2 * len(stems)), squeeze=False)
    for r, s in enumerate(stems):
        k = kept[s]
        un, bm = k["union"].numpy(), k["base"].numpy()
        imgs, kinds = [k["X"][c].numpy() for c in conds], ["traffic"] * len(conds)
        for c in conds:
            p = k["out"][c][model].numpy()
            p = (p > thresh).astype(float) if thresh is not None else p
            imgs.append(p); kinds.append("map")
            if masked:
                mk = un if masked == "union" else k["M"][c].numpy()
                rgb = np.repeat(p[..., None], 3, axis=-1)
                rgb[~mk] = UNKNOWN
                imgs.append(rgb); kinds.append("map")
        imgs.append(k["Y"].numpy()); kinds.append("map")
        for c, (ax, img, kind) in enumerate(zip(axs[r], imgs, kinds)):
            ax.imshow(img, origin="lower", interpolation="nearest",
                      **({"cmap": "viridis"} if kind == "traffic" else {} if img.ndim == 3 else {"cmap": "gray", "vmin": 0, "vmax": 1}))
            if outline:
                ax.contour(bm, levels=[0.5], colors="red", linewidths=0.5, origin="lower")
                ax.contour(un, levels=[0.5], colors="cyan", linewidths=0.5, origin="lower")
            ax.set_title(f"{s}  {cols[c]}" if c == 0 else cols[c], fontsize=9)
            ax.axis("off")
    title = [] if not outline else [f"red = {base} walked mask, cyan = union of walked masks"]
    title += [f"slate = outside {masked} walked mask" if masked else "no masking"]
    title += [] if thresh is None else [f"walkable if p > {thresh}"]
    plt.suptitle(", ".join(title), y=1.0)
    plt.tight_layout()
    if path is None:
        plt.show()
    else:
        fig.savefig(path, dpi=80, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------- learning over time: how many walkers does a map need?
K_STATS = (5, 10, 25, 50, 75, 100, 150, 200, 250)    # graph
K_RENDER = (5, 25, 50, 100, 250)                     # side-by-side render / gif frames


def _pad4(a):
    H, W = a.shape[-2:]
    return np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, (-H) % 4), (0, (-W) % 4)])


@torch.no_grad()
def eval_k_sweep(aptgan, walls, paths, ks=K_STATS, err=3, threshs=(0.6,), seed=0, device="mps", keep=(), keep_ks=K_RENDER):
    """NESTED subsets of one plan's commuters: the first k of a fixed shuffle, so k=50 is k=25 plus 25 more people.
       Each trace gets its own drift draw, so a person's drifted trace is identical at every k.
       Scored in two regions:
         own    the walked mask at this k (grows with k)
         final  the walked mask at the largest k (fixed, so scores are comparable across k)
       -> (df, kept); kept[stem][k] = dict(X traffic, M, out{model: prob}), plus kept[stem]["Y"], ["final"]"""
    import pandas as pd
    from rasterize import add_drift, rasterize_x, label_from, loss_mask
    aptgan.eval(); [g.eval() for g in walls.values()]
    ks = sorted(ks)
    rows, kept = [], {}
    for j, p in enumerate(paths):
        t0 = time.time()
        z = load_npz(p)
        traces = np.split(z["raw"], np.cumsum(z["lengths"])[:-1])
        order = np.random.default_rng([seed, j]).permutation(len(traces))
        raw = [traces[i] for i in order]
        drifted = [add_drift(t, np.random.default_rng([seed, j, int(i)]), err) for t, i in zip(raw, order)]
        Y0 = label_from(z["walkable"])
        origin, shape = z["origin"], Y0.shape
        Y = torch.from_numpy(_pad4(Y0)[None, None].astype(np.float32))
        final = torch.from_numpy(_pad4(loss_mask(raw[:ks[-1]], origin, shape))[None, None].astype(np.float32))
        walk_px = Y.sum().item()
        if p.stem in keep:
            kept[p.stem] = {"Y": Y[0, 0], "final": final[0, 0].bool()}
        for k in ks:
            X = torch.from_numpy(_pad4(rasterize_x(drifted[:k], origin, shape))[None])
            M = torch.from_numpy(_pad4(loss_mask(raw[:k], origin, shape))[None, None].astype(np.float32))
            outs = run_pipeline(aptgan, walls, X, M, device)
            cov = (M.bool() & Y.bool()).sum().item() / max(walk_px, 1)
            for name, prob in outs.items():
                for th in threshs:
                    for rg, m in (("own", M), ("final", final)):
                        wi, wu, ai, au = iou_counts(prob, Y, m, th)[0]
                        rows.append(dict(plan=p.stem, parent=p.stem[:2], k=k, model=name, thresh=th, region=rg,
                                         walk_i=wi, walk_u=wu, wall_i=ai, wall_u=au, coverage=cov))
            if p.stem in keep and k in keep_ks:
                kept[p.stem][k] = dict(X=X[0, 0], M=M[0, 0].bool(), out={n: o[0, 0] for n, o in outs.items()})
        print(f"{j + 1}/{len(paths)} {p.stem}: {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), kept


def summarize_k(df):
    """pool pixels per (parent, k), average parents equally -> one row per (model, thresh, region, k)"""
    g = df.groupby(["model", "thresh", "region", "k", "parent"])[["walk_i", "walk_u", "wall_i", "wall_u"]].sum()
    g["walk"], g["wall"] = g.walk_i / g.walk_u, g.wall_i / g.wall_u
    g["miou"] = (g.walk + g.wall) / 2
    g["coverage"] = df.groupby(["model", "thresh", "region", "k", "parent"]).coverage.mean()
    per_parent = g[["miou", "wall", "walk", "coverage"]].reset_index()
    overall = per_parent.groupby(["model", "thresh", "region", "k"])[["miou", "wall", "walk", "coverage"]].mean()
    return overall, per_parent


MODEL_STYLE = {"aptgan": ("--", "tab:gray"), "wallgan": ("-", "tab:blue"), "wallgan_robust": ("-", "tab:orange")}


def plot_k_sweep(overall, per_parent=None, thresh=0.6, path=None, parent_model="aptgan"):
    """three panels vs number of walkers (log x): wall IoU, mIoU (both in the fixed final-k mask), coverage.
       One line per model in the results; thin lines = individual parent buildings for parent_model."""
    import matplotlib.pyplot as plt
    o = overall.reset_index()
    o = o[(o.thresh == thresh) & (o.region == "final")]
    models = list(o.model.unique())
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col, lab in zip(axs, ["wall", "miou", "coverage"],
                            ["wall IoU (final-k mask)", "mIoU (final-k mask)", "share of walkable floor walked"]):
        if per_parent is not None and col != "coverage":
            color = MODEL_STYLE.get(parent_model, ("-", "tab:green"))[1]
            pp = per_parent[(per_parent.thresh == thresh) & (per_parent.region == "final") & (per_parent.model == parent_model)]
            for par, d in pp.groupby("parent"):
                ax.plot(d.k, d[col], color=color, alpha=0.25, lw=1)
                ax.annotate(par, (d.k.iloc[-1], d[col].iloc[-1]), fontsize=7, color=color, alpha=0.6,
                            xytext=(3, 0), textcoords="offset points", va="center")
        for model in (models[:1] if col == "coverage" else models):   # coverage is the same for every model
            ls, color = MODEL_STYLE.get(model, ("-", "tab:green"))
            d = o[o.model == model]
            ax.plot(d.k, d[col], ls, marker="o", color="black" if col == "coverage" else color,
                    label=model if col != "coverage" else None)
        ax.set_xscale("log")
        ax.set_xticks(sorted(o.k.unique()))
        ax.set_xticklabels(sorted(o.k.unique()))
        ax.set_xlabel("walkers (A* commuters)")
        ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].legend()
    plt.suptitle(f"how many walkers does the map need?  (test set, drift 3, walkable if p > {thresh})", y=1.02)
    plt.tight_layout()
    if path is None:
        plt.show()
    else:
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)


def _k_panel(kept, s, k, model, thresh, masked):
    p = kept[s][k]["out"][model].numpy()
    p = (p > thresh).astype(float) if thresh is not None else p
    rgb = np.repeat(p[..., None], 3, axis=-1)
    if masked:
        rgb[~kept[s][k]["M"].numpy()] = UNKNOWN
    return rgb


def render_k(kept, ks=K_RENDER, model="wallgan", thresh=0.6, masked=True, path=None):
    """two rows per kept plan: traffic at each k, then the model map at each k (+ label at the end).
       masked=True paints slate blue outside the walked mask AT THAT k."""
    import matplotlib.pyplot as plt
    stems = list(kept)
    fig, axs = plt.subplots(2 * len(stems), len(ks) + 1, figsize=(3.2 * (len(ks) + 1), 6.4 * len(stems)), squeeze=False)
    for r, s in enumerate(stems):
        for c, k in enumerate(ks):
            a, b = axs[2 * r, c], axs[2 * r + 1, c]
            a.imshow(kept[s][k]["X"].numpy(), origin="lower", interpolation="nearest", cmap="viridis")
            b.imshow(_k_panel(kept, s, k, model, thresh, masked), origin="lower", interpolation="nearest")
            a.set_title(f"{s}  k = {k}  traffic" if c == 0 else f"k = {k}  traffic", fontsize=9)
            b.set_title(f"k = {k}  {model}", fontsize=9)
        axs[2 * r + 1, -1].imshow(kept[s]["Y"].numpy(), origin="lower", interpolation="nearest", cmap="gray", vmin=0, vmax=1)
        axs[2 * r + 1, -1].set_title("label", fontsize=9)
        axs[2 * r, -1].set_visible(False)
        for ax in axs[2 * r:2 * r + 2].ravel():
            ax.axis("off")
    plt.suptitle("same building, more walkers" + (", slate = not walked yet" if masked else "")
                 + ("" if thresh is None else f", walkable if p > {thresh}"), y=1.0)
    plt.tight_layout()
    if path is None:
        plt.show()
    else:
        fig.savefig(path, dpi=80, bbox_inches="tight")
        plt.close(fig)


def gif_k(kept, stem, path, ks=K_RENDER, model="wallgan", thresh=0.6, masked=True, hold=12, fade=8, ms=80, width=900):
    """learning-over-time gif for one building: traffic | map, crossfading k -> next k.
       hold = frames each k is shown, fade = blend frames between ks, ms = frame duration."""
    import matplotlib
    import matplotlib.pyplot as plt
    from PIL import Image
    cmap = matplotlib.colormaps["viridis"]
    keyframes = []
    for k in ks:
        tr = kept[stem][k]["X"].numpy()
        tr = cmap(tr / max(kept[stem][ks[-1]]["X"].numpy().max(), 1e-6))[..., :3]   # same color scale for every k
        mp = _k_panel(kept, stem, k, model, thresh, masked)
        gap = np.ones((tr.shape[0], 8, 3))
        img = np.concatenate([tr, gap, mp], axis=1)[::-1]                             # origin="lower"
        fig = plt.figure(figsize=(img.shape[1] / 100, img.shape[0] / 100 + 0.45), dpi=100)
        ax = fig.add_axes([0, 0, 1, img.shape[0] / (img.shape[0] + 45)])
        ax.imshow(img, interpolation="nearest"); ax.axis("off")
        fig.text(0.5, 0.985, f"{stem}:  {k} walkers", ha="center", va="top", fontsize=14)
        fig.canvas.draw()
        keyframes.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(np.float32))
        plt.close(fig)
    frames = []
    for i, a in enumerate(keyframes):
        frames += [a] * hold
        if i + 1 < len(keyframes):
            b = keyframes[i + 1]
            top = a.shape[0] - int(round(a.shape[0] * (a.shape[0] - 45) / a.shape[0]))   # title strip: switch, don't blend
            for t in np.linspace(0, 1, fade + 2)[1:-1]:
                f = (1 - t) * a + t * b
                f[:top] = b[:top]
                frames.append(f)
    frames += [keyframes[-1]] * hold * 2
    pil = [Image.fromarray(f.astype(np.uint8)) for f in frames]
    h = int(pil[0].height * width / pil[0].width)
    pil = [im.resize((width, h), Image.LANCZOS) for im in pil]
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=ms, loop=0)
