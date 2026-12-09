# GIFs

Built from the frame folders in `docs/figures/` by `docs/figures/make_gifs.py` (re-run it after re-rendering frames). Every GIF loops and holds its last frame for 2 s.

## Real walks (apartment complex)

| File | Frames | What it shows | Notes section |
|---|---|---|---|
| `map_traces_grid_fixed_unfixed_full_c80.gif` | 50 | aptgan walkable probability as walks are added (n = 1 … 50), 2 × 2: fixed / unfixed × no cutoff / 80 s cutoff | 9.13 |
| `map_traces_fixed_full.gif` | 50 | same, fixed (compass) only, no cutoff | 9.13 |
| `map_traces_fixed_c80.gif` | 50 | fixed, each walk cut at 80 s | 9.13 |
| `map_traces_unfixed_full.gif` | 50 | unfixed (line fit), no cutoff | 9.13 |
| `map_traces_unfixed_c80.gif` | 50 | unfixed, cut at 80 s | 9.13 |
| `time_lapse_cutoff_10_to_180s.gif` | 18 | the 50-walk map with every walk cut at 10 s … 180 s: the map growing as walking time (and drift) builds up | 9.12–13 |
| `thresholds_0.1_to_0.9.gif` | 9 | the 50-walk maps cut at walkable prob 0.1 … 0.9 | 9.13 |
| `heatmap_time_fixed_unfixed.gif` | 106 | the app in use: all 52 walks played back together, one frame per 10 s (0:00 … 17:30), over the 52-walk map | 9.13 |
| `heatmap_time_fixed.gif` | 106 | same, fixed only | 9.13 |
| `heatmap_time_unfixed.gif` | 106 | same, unfixed only | 9.13 |
| `single_walks_compass_vs_linefit.gif` | 52 | each walk alone, compass-aligned vs line fit (walk 12: 53° apart) | 9.11 |

## Training (simulated data)

Each frame is one validation sample sheet (traffic | prediction | label on 4 validation buildings), labelled with its epoch.

| File | Frames | Run |
|---|---|---|
| `training_aptgan_no_drift.gif` | 100 | aptgan trained on clean traces (epochs 0–99) |
| `training_aptgan_drift_3.gif` | 20 | trained at drift 3 |
| `training_aptgan_drift_5.gif` | 20 | trained at drift 5 |
| `training_aptgan_drift_10.gif` | 20 | trained at drift 10 |
| `training_aptgan_drift_4.5_chosen.gif` | 10 | drift 4.5, the chosen model (`aptgan_best.pt`, epoch 11) |
| `training_wallgan_resnet.gif` | 24 | wallgan, ResNet generator |
| `training_wallgan_unet_robust.gif` | 20 | wallgan, U-Net ("wallgan_robust") |

## Already made in testing (not copied here, 92 MB)

In `docs/figures/05_test_experiments/`: `ksweep_<building>.gif` (traffic as walkers are added, k = 5 … 250, for test buildings 03, 13, 16, 18), and `ksweep_aptgan_*`, `ksweep_wallgan_*`, `ksweep_wallgan_robust_*` (the maps for the same sweep). Section 7.
