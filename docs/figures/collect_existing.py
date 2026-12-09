"""Copy every existing figure in the repo into docs/figures/, renamed by topic (run from the repo root).

Re-runnable: overwrites its own copies, never touches the sources. Notebook figures are first
extracted from the notebooks' saved outputs (docs/figures/notebooks/<nb>/cellNN_k.png).
"""
import base64, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs" / "figures"

# 1. extract notebook outputs
NBS = {"training/data_generation.ipynb": "data_generation", "training/testbench_ronin.ipynb": "testbench_ronin",
       "testing/playing_with_models.ipynb": "playing_with_models", "heatmap/heatmap_playground.ipynb": "heatmap_playground"}
for nb, name in NBS.items():
    cells = json.load(open(ROOT / nb))["cells"]
    for i, c in enumerate(cells):
        k = 0
        for o in c.get("outputs", []):
            if "image/png" in o.get("data", {}):
                k += 1
                p = FIG / "notebooks" / name / f"cell{i:02d}_{k}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(base64.b64decode(o["data"]["image/png"]))

NB = "docs/figures/notebooks/"
# 2. source -> topic folder / new name
COPY = {
    # RoNIN on iPhone (training/testbench_ronin.ipynb)
    NB + "testbench_ronin/cell02_1.png": "01_ronin_iphone/first_iphone_ronin_trace.png",
    NB + "testbench_ronin/cell06_1.png": "01_ronin_iphone/samplerate_longwalk.png",
    NB + "testbench_ronin/cell07_1.png": "01_ronin_iphone/samplerate_pacing_short.png",
    NB + "testbench_ronin/cell08_1.png": "01_ronin_iphone/samplerate_pacing_long.png",
    NB + "testbench_ronin/cell10_1.png": "01_ronin_iphone/three_test_walks.png",
    # simulation (training/data_generation.ipynb)
    NB + "data_generation/cell04_1.png": "02_simulation/01_box_ground_truth.png",
    NB + "data_generation/cell07_1.png": "02_simulation/02_box_bouncers_drift.png",
    NB + "data_generation/cell08_1.png": "02_simulation/03_box_astar_commuters.png",
    NB + "data_generation/cell09_1.png": "02_simulation/04_complex_env.png",
    NB + "data_generation/cell10_1.png": "02_simulation/05_complex_env_commuters.png",
    NB + "data_generation/cell12_1.png": "02_simulation/06_traced_library_plan.png",
    NB + "data_generation/cell16_1.png": "02_simulation/07_five_input_channels.png",
    "training/rasterize_check.png": "02_simulation/08_rasterize_check.png",
    # aptgan training (training/data_generation.ipynb)
    NB + "data_generation/cell22_1.png": "03_aptgan_training/01_first_run_sanity.png",
    NB + "data_generation/cell23_1.png": "03_aptgan_training/02_no_drift_early_epoch.png",
    NB + "data_generation/cell23_2.png": "03_aptgan_training/03_no_drift_late_epoch.png",
    NB + "data_generation/cell23_3.png": "03_aptgan_training/04_no_drift_learning_curves.png",
    NB + "data_generation/cell25_1.png": "03_aptgan_training/05_no_drift_best_prob.png",
    NB + "data_generation/cell25_2.png": "03_aptgan_training/06_no_drift_best_thresh.png",
    NB + "data_generation/cell27_1.png": "03_aptgan_training/07_drift_3_5_10_curves.png",
    NB + "data_generation/cell29_1.png": "03_aptgan_training/08_drift45_variants_at_test_drift3.png",
    NB + "data_generation/cell32_1.png": "03_aptgan_training/09_all_runs_curves.png",
    # held-out test experiments (testing/playing_with_models.ipynb + testing/outputs)
    NB + "playing_with_models/cell08_1.png": "05_test_experiments/ksweep_graph_notebook.png",
    # heatmap (heatmap/heatmap_playground.ipynb)
    NB + "heatmap_playground/cell02_1.png": "06_heatmap/01_single_point.png",
    NB + "heatmap_playground/cell02_2.png": "06_heatmap/02_two_clusters.png",
    NB + "heatmap_playground/cell02_3.png": "06_heatmap/03_uniform_door_centre.png",
    NB + "heatmap_playground/cell04_1.png": "06_heatmap/04_edge_check_spread_then_crop.png",
    NB + "heatmap_playground/cell04_2.png": "06_heatmap/05_sim_building_10min.png",
    NB + "heatmap_playground/cell04_3.png": "06_heatmap/06_over_aptgan_output.png",
}
for f in (ROOT / "testing/outputs").iterdir():
    if f.suffix in (".png", ".gif"):
        COPY[f"testing/outputs/{f.name}"] = f"05_test_experiments/{f.name}"
for f in (ROOT / "kalaman/out").glob("*.png"):
    COPY[f"kalaman/out/{f.name}"] = f"07_real_data/compass_kalman/{f.name}"
for f in (ROOT / "server/aptgans_legacy").glob("*.png"):
    COPY[f"server/aptgans_legacy/{f.name}"] = f"07_real_data/legacy_line_fit_series/{f.name}"
for f in (ROOT / "server/backups/before_fixed_unfixed_split_2026-12-06/aptgans").glob("*.png"):
    COPY[f"server/backups/before_fixed_unfixed_split_2026-12-06/aptgans/{f.name}"] = f"07_real_data/compass_series_dec6/{f.name}"
for f in (ROOT / "server/backups/before_dedupe_trace8_2026-12-06/aptgans").glob("*.png"):
    COPY[f"server/backups/before_dedupe_trace8_2026-12-06/aptgans/{f.name}"] = f"07_real_data/with_duplicate_walk/{f.name}"
for f in (ROOT / "server/aptgans").glob("*.png"):
    COPY[f"server/aptgans/{f.name}"] = f"07_real_data/server_aptgans/{f.name}"
for f in (ROOT / "server/heatmaps").glob("*.png"):
    COPY[f"server/heatmaps/{f.name}"] = f"07_real_data/server_heatmaps/{f.name}"
# training epoch samples (GIF frames of a model learning)
for run in ["no_err/20261126_204046", "drift_03/20261127_103206", "drift_05/20261127_124246",
            "drift_10/20261127_145313", "drift_4.5_val3/20261127_194724",
            "wallgan_probonly/20261129_201705", "wallgan_unet/20261129_232704"]:
    for f in sorted((ROOT / "training/runs" / run / "samples").glob("*.png")):
        COPY[f"training/runs/{run}/samples/{f.name}"] = f"04_training_epochs/{run.split('/')[0]}/{f.name}"

for src, dst in COPY.items():
    d = FIG / dst
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / src, d)
print(f"copied {len(COPY)} figures")
