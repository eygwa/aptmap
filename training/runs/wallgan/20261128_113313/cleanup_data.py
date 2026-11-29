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
    def __init__(self, folders, augment=True):
        self.augment = augment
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
        x = np.stack([d["inp"][i] / 255.0, d["m"][i].astype(np.float64), d["traffic"][i] / TRAFFIC_SCALE])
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


def bank_loader(folders, weights, batch_size=8, n_batches=500, augment=True, seed=None):
    """train: bank_loader({"aptgan": ..., "corrupt": ...}, {"aptgan": .7, "corrupt": .3})"""
    ds = BankDataset(folders, augment=augment)
    sampler = MixedBatchSampler(ds.sizes(), weights, batch_size, n_batches, seed)
    return DataLoader(ds, batch_sampler=sampler, num_workers=0)   # data is in memory: workers not needed


def val_loader(folder, batch_size=8):
    """fixed order, no augmentation, single source: real aptgan output on val plans"""
    ds = BankDataset({"val": folder}, augment=False)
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
        out[f"walk_{parent}"], out[f"wall_{parent}"] = wi / max(wu, 1), ai / max(au, 1)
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
