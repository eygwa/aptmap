"""Stitch the frame folders in docs/figures/ into GIFs in docs/figures/gifs/ (Pillow only; re-runnable).

    python3 docs/figures/make_gifs.py

Each GIF holds its last frame longer so the end state is readable before it loops.
The walker-sweep GIFs from testing already exist in 05_test_experiments/ and are not rebuilt.
"""
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FIG = Path(__file__).resolve().parent
OUT = FIG / "gifs"

# (frames glob, output name, ms per frame, max width px, label frames with their epoch number)
JOBS = [
    ("map_traces/grid/n*.png",              "map_traces_grid_fixed_unfixed_full_c80.gif", 250, 800, False),
    ("map_traces/fixed_full/n*.png",        "map_traces_fixed_full.gif",                  250, 600, False),
    ("map_traces/fixed_c80/n*.png",         "map_traces_fixed_c80.gif",                   250, 600, False),
    ("map_traces/unfixed_full/n*.png",      "map_traces_unfixed_full.gif",                250, 600, False),
    ("map_traces/unfixed_c80/n*.png",       "map_traces_unfixed_c80.gif",                 250, 600, False),
    ("heatmap_time/pair/t*.png",            "heatmap_time_fixed_unfixed.gif",             150, 900, False),
    ("heatmap_time/fixed/t*.png",           "heatmap_time_fixed.gif",                     150, 600, False),
    ("heatmap_time/unfixed/t*.png",         "heatmap_time_unfixed.gif",                   150, 600, False),
    ("thresholds/t*.png",                   "thresholds_0.1_to_0.9.gif",                  700, 800, False),
    ("time_lapse/c*.png",                   "time_lapse_cutoff_10_to_180s.gif",           400, 900, False),
    ("single_walks/walk*.png",              "single_walks_compass_vs_linefit.gif",        700, 585, False),
    ("04_training_epochs/no_err/*.png",           "training_aptgan_no_drift.gif",         100, 500, True),
    ("04_training_epochs/drift_03/*.png",         "training_aptgan_drift_3.gif",          300, 500, True),
    ("04_training_epochs/drift_05/*.png",         "training_aptgan_drift_5.gif",          300, 500, True),
    ("04_training_epochs/drift_10/*.png",         "training_aptgan_drift_10.gif",         300, 500, True),
    ("04_training_epochs/drift_4.5_val3/*.png",   "training_aptgan_drift_4.5_chosen.gif", 400, 500, True),
    ("04_training_epochs/wallgan_probonly/*.png", "training_wallgan_resnet.gif",          250, 500, True),
    ("04_training_epochs/wallgan_unet/*.png",     "training_wallgan_unet_robust.gif",     250, 500, True),
]
HOLD_MS = 2000


def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def build(pattern, name, ms, width, label):
    files = sorted(FIG.glob(pattern))
    if not files:
        print("skip (no frames):", pattern)
        return None
    frames = []
    for f in files:
        im = Image.open(f).convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        if label:
            ep = int(re.search(r"(\d+)", f.stem).group(1))
            framed = Image.new("RGB", (im.width, im.height + 36), "white")   # label strip above the frame
            framed.paste(im, (0, 36))
            ImageDraw.Draw(framed).text((8, 5), f"epoch {ep}", fill="black", font=font(24))
            im = framed
        frames.append(im)
    # one shared palette from a few frames keeps colours stable across the animation
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 3))
    for i, k in enumerate((0, len(frames) // 2, len(frames) - 1)):
        sample.paste(frames[k], (0, frames[0].height * i))
    pal = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durations = [ms] * (len(q) - 1) + [HOLD_MS]
    OUT.mkdir(exist_ok=True)
    q[0].save(OUT / name, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
    return len(q)


if __name__ == "__main__":
    for job in JOBS:
        n = build(*job)
        if n:
            print(f"{job[1]}: {n} frames, {(OUT / job[1]).stat().st_size / 1e6:.1f} MB")
