# HushView / AptMap: presentation notes (Dec 9)

The path from idea to where the project is now, in order. Numbers are from the repo's run files and from the real recordings. Lines marked **TODO** need filling in before the talk.

**One-line pitch:** phone motion sensors only → RoNIN walking paths → two-stage GAN (aptgan → wallgan) → indoor floor plan → crowd heat map, for finding a quiet place to study.

---

## 1. The goal

- Class project for *AI in Mobile Compute Environments*, UT Dallas, Fall 2026.
- Find a quiet place to study using only how people already move through a building.
- No cameras, beacons, Wi-Fi fingerprinting or building setup: only phone sensors (accelerometer, gyroscope, magnetometer, barometer).
- Planned pipeline: phone sensors → positioning (RoNIN) → floor-plan model → crowd heat map (where people settle) → study-spot finder (crowd density counts *against* a spot).
- Design goals:
  - Zero setup.
  - Efficient: compact uploads, heavy models on the server.
  - Private: only group-level density is shown, with a minimum crowd size per zone.

## 2. What it builds on

- **RoNIN** (Herath et al., ICRA 2020): a learned model that turns phone motion data into a walking path. Used as-is for positioning.
- **SmallMap** (Hong et al., IMWUT 2024): road maps from noisy delivery-driver GPS traces with a two-stage conditional GAN. Gave us the generator design and the two-stage idea (their stage 2 is LineGAN; ours is our own wallgan).
- **CrowdInside** (Alzantot & Youssef, SIGSPATIAL 2012): crowdsourced indoor floor plans from phone traces. The closest earlier system to our goal.
- **pix2pix** (Isola et al., 2017): the loss setup (L1/BCE + adversarial), Adam with β1 = 0.5 and lr 2e-4, and the PatchGAN discriminator.
- **CycleGAN** (Zhu et al., 2017): the ResNet-style generator and the learning-rate decay schedule.

## 3. Getting RoNIN to run on iPhone data

- Built a small iOS logging app with Core Motion that saves accelerometer, gyroscope, magnetometer and barometer readings to CSV.
- RoNIN was trained on Android phones, so the iPhone data had to match Android's conventions (verified 2026-11-10):
  - **Units:** iOS reports acceleration in g; multiply by −9.80665 to get m/s², so a phone lying face-up reads about +9.8 on z.
  - **Orientation:** the iOS device-motion quaternion maps device → world directly, the same as Android's game rotation vector, so no inversion is needed. Checked with a tilted pose: median error 0.29 m/s² vs 12.2 when inverted.
  - **Sample rate:** RoNIN expects 200 Hz, so 100 Hz recordings are upsampled to 200 Hz, using SLERP (spherical interpolation) for orientations.
- Stock RoNIN ran on recorded walks and produced believable paths outdoors.
- **Sample-rate test:** record at 100 Hz, thin it out in Python, upsample back to 200 Hz, and compare with the full-rate path.

  | Rate | Result |
  |---|---|
  | 100 Hz | essentially the same as 200 Hz (max difference ~0.3 m) |
  | 50 Hz | under 1 m off over 6 min |
  | 25 Hz | sometimes fails on aimless walking |
  | 12.5 Hz and below | unusable |

  Conclusion: 50 Hz is mostly usable, and there's no reason to send more than 100 Hz.
- Planned (not built) live architecture: the phone does simple step-based dead reckoning for the live position, and the server runs RoNIN and sends corrections. RoNIN stays on the server so it can be swapped or tuned without an app update.

## 4. Synthetic training data

There aren't real floor plans paired with real walking traces, so the training data is simulated.

- **Floor plans:**
  - 18 real library floor plans found online and hand-traced to JSON: outline, interior walls and obstacles (shelves, building cores, rooms), points of interest (POIs) with weights and dwell times, and scale in m/px.
  - Each plan has one door, placed at (0, 0) and facing +y.
- **Variants** (`make_variants.py`):
  - 280 variants of those plans: shelves moved, new doorways, partitions, closed rooms, mirrored or stretched buildings, new entrances, reshuffled POIs.
  - Checks reject any variant with an unreachable POI or an aisle narrower than 0.9 m.
  - 298 plans in total, labelled on a 0.1 m walkable/wall grid.
- **Commuter simulation:**
  - Each simulated person enters at the door, walks between POIs using A* pathfinding, lingers at each, and eventually leaves.
  - Walking speed is drawn once per person from a normal distribution with mean 1.34 m/s and s.d. 0.37, clipped to 0.5–2.2.
  - Positions every 0.1 s (10 Hz); each person stays 1 min to 3 h.
  - 100 or 250 people per plan; clean traces saved: 298 files, ~459 MB, ~10 h to generate.
- **Drift model:**
  - Random-walk position error added when an example is loaded, freshly drawn every time.
  - Measured as `err_10min`: the spread of position error after 10 min of walking. It grows with √time and is zero while standing still.
  - Reference point: the RoNIN paper reports about 0.3 m of drift per 10 m in good conditions.
- **Model input** (0.2 m/px, 256×256 crops = 51.2 m):
  - 5 channels: traffic, coverage, direction of travel (cos 2θ, sin 2θ), and dwell time.
  - Doubling the angle (2θ) means a corridor walked both ways doesn't cancel itself out.
- **Loss mask:** only pixels within 2.5 m of the *true* (undrifted) traces count toward the loss.

## 5. Stage 1: aptgan (traces → walkable map)

- **Generator:** ResNet-style, following SmallMap: 7×7 input layer, 2 downsampling steps, 6 residual blocks, 2 upsampling steps, 7×7 output layer. 7.8M parameters; it sees about ±12 m around each pixel.
- **Discriminator:** conditional PatchGAN that judges 70 px patches; 2.8M parameters.
- **Loss:** masked BCE (weighted ×50) + Dice on the wall class + adversarial loss, with the GAN switched on at epoch 10.
- **Split:** by parent building, never by variant. 10 training buildings, validation = {05, 08, 12, 15}, test = {03, 13, 16, 18}.
- **Metric:** walkable IoU and wall IoU inside the loss mask; mIoU = mean of the two. Walkable IoU is nearly automatic (~75% of masked pixels are walkable), so **wall IoU is the number that matters**.

**Cross-drift results** (validation; rows = drift trained on, columns = drift tested at, both in m per 10 min):

| Trained at \ tested at | 0 | 3 | 5 | 10 |
|---|---|---|---|---|
| no drift (mIoU / wall) | 0.675 / 0.50 | 0.444 / 0.10 | 0.413 / 0.04 | 0.399 / 0.02 |
| 3 | 0.550 / 0.31 | 0.552 / 0.30 | 0.476 / 0.15 | 0.410 / 0.03 |
| 5 | 0.545 / 0.32 | 0.562 / 0.33 | 0.533 / 0.26 | 0.441 / 0.09 |
| 4.5, epoch 11 (**chosen**) | 0.546 / 0.32 | 0.568 / 0.34 | 0.539 / 0.28 | 0.442 / 0.09 |
| 10 | 0.457 / 0.19 | 0.504 / 0.25 | 0.519 / 0.26 | 0.495 / 0.19 |

Takeaways:
- **Training with drift is required.** A model trained on clean traces collapses on drifted ones (wall IoU 0.50 → 0.10 at drift 3).
- **Train at 3–5.** That clearly beats training at 0 or 10 when testing at 3. Training slightly above the expected drift adds robustness.
- **3 vs 4.5 vs 5 is within run-to-run noise:** two identical runs differed by up to 0.03 mIoU and 0.05 wall IoU.
- **At drift 10 the output is mostly made up.** That sets the **requirement: about ≤3 m of drift per 10 min of walking**; past ~5 it falls apart.
- **Every run peaks early (epochs 3–11), then overfits.** There are only 10 training buildings.
- **The GAN helps only slightly.** Wall IoU rises ~0.02 right after it switches on, then the discriminator overpowers the generator and the gain fades.
  - Why: blurry output scores best on IoU when positions are uncertain, and the GAN pushes for sharp walls that are often in the wrong place.
  - Trying to weaken the discriminator (noise on its inputs, masking what it sees) only delayed this.
- **Known artifact:** horizontal stripes along the bottom rows of every output.

## 6. Stage 2: wallgan (blurry walkable map → clean floor plan)

- **Job:** clean up stage 1's map by closing gaps in walls, restoring obstacles stage 1 lost, and removing false walls.
- **Bug found 2026-11-29: input leak.** The first wallgan took 3 inputs: the stage-1 map, the loss mask and traffic. The mask was built from the *true* (undrifted) traces, so at test time the model was effectively given the real walking paths.
  - With an honest mask built from drifted traces, it scored test mIoU 0.448 / wall 0.149, **below aptgan alone** (0.512 / 0.310). Its apparent gain came entirely from the leak.
  - All of its results were thrown out.
  - **Lesson:** every model input must be computable from what a phone actually reports.
- **Retrain:** input is the stage-1 map only. Training mixes two sources, 70/30 per batch:
  - real aptgan output on training buildings, at drift 4–6;
  - synthetically corrupted ground truth (`corrupt()`): missing obstacles, gaps, false walls, warping, blur, blotches, and the bottom-row stripes. Its strength was matched to real aptgan output on validation.
- **Results** (validation mIoU; the "do-nothing" baseline is aptgan's output simply cut at 0.5):

  | Model | Val mIoU |
  |---|---|
  | do-nothing baseline | 0.555 |
  | wallgan, ResNet (epoch 20) | 0.561 |
  | wallgan, U-Net ("wallgan_robust", epoch 11) | 0.541 |

  **wallgan is roughly a wash:** +0.006, which is within run-to-run noise.

## 7. Experiments on the held-out test buildings (simulated traces, drift 3)

**How many walkers does a map need?** (`testing/outputs/ksweep_*`; first k of 250 people, cut at 0.6)

| Walkers | 5 | 25 | 50 | 100 | 250 |
|---|---|---|---|---|---|
| Floor covered | 52% | 80% | 88% | 91% | 93% |
| aptgan mIoU / wall | 0.410 / 0.21 | 0.458 / 0.21 | 0.481 / 0.24 | 0.507 / 0.29 | 0.511 / 0.31 |
| + wallgan mIoU / wall | 0.410 / 0.18 | 0.456 / 0.20 | 0.492 / 0.27 | 0.515 / 0.32 | 0.519 / 0.34 |

- The map improves steadily up to about 100 walkers, then levels off.
- wallgan only helps once there are about 50 or more walkers (about +0.03 wall IoU at 250); with few walkers it slightly hurts.
- Crossfade GIFs for the talk are in `testing/outputs/ksweep_*.gif`.

**"Bouncer" test** (`testing/outputs/bouncer_*`): does more floor coverage give a better map?
- Three versions of each test building:
  - **Control:** 250 commuters.
  - **Control plus:** 250 + 25 more commuters.
  - **Bouncers:** 250 + 25 "bouncers" that walk straight lines and turn randomly when they hit a wall.
- **More commuters made no difference** (aptgan mIoU 0.512 → 0.511).
- **Bouncers raised coverage (93% → 99.5%) but made the map worse:** aptgan mIoU 0.512 → 0.473, wall 0.31 → 0.27.
- **In the area only the extra walkers reached, bouncers did much worse:** 0.27 vs 0.39.
- **Takeaway:** the model learned what A* commuters look like. Motion unlike its training data (wandering) hurts more than the extra coverage helps. This matters for real people, who wander.

## 8. The full-stack app and server (Nov 30 – Dec 5)

The original plan was to show each part separately. Instead it got wired up end to end.

**iOS app (HushView Logger)**
- Records at 200 Hz (fixed). **Finding:** the iPhone delivers at most ~100 Hz no matter what is requested; the server upsamples to 200 Hz anyway.
- **"Mark rest" button** while recording, which saves the sample numbers where it was tapped to `rest_ticks.json`.
- **Upload** button on each saved session: you type a server URL and it POSTs the session as JSON (`name`, `meta`, `device_motion` CSV, `barometer` CSV, `rest_ticks`).

**Server** (`server/server.py`, plain Python HTTP server, models loaded once at startup)
- **`POST /write_trace`:** CSV → RoNIN input → windows → RoNIN → positions at 10 Hz → stored in `traces.npz`.
  - For each "Mark rest" tap, the person is made to stand still at that point for a random 1–3 min (simulated dwell for the heatmap; was 1–10 min until Dec 6).
  - Rejects malformed or out-of-range rest marks.
- **`POST /draw_map?n=&start=`:**
  - Uses traces `[start:n]` (default: all). `?start=` was added Dec 6 so the compass-aligned walks can be mapped on their own.
  - Aligns each trace to the door frame and builds the 5-channel input.
  - Runs aptgan and saves the map and a render with three panels: traffic, walkable probability, and the map cut at 0.6.
- **`POST /render_heatmap?n=&start=`:** density of each person's latest position, drawn over the walkable map.
- **Since Dec 6:** each upload also gets a compass heading (after RoNIN, so RoNIN's input is unchanged), and the raw upload is saved to `server/raw_uploads/` so traces can be rebuilt without re-recording. See section 9, item 10.
- **Fixed vs unfixed split (Dec 6, final setup for the talk):**
  - Every upload is written to two files at the same index: `traces_fixed.npz` (with the compass angle) and `traces_unfixed.npz` (without it). Positions, timestamps and rest pauses are identical; the only difference is how the walk is turned into the door frame.
  - `/draw_map` and `/render_heatmap` always produce both, through the same pipeline: `aptgan_<n>_fixed.png` (compass alignment) and `aptgan_<n>_unfixed.png` (door line fit only). Same aptgan model (`aptgan_best.pt`) for both; only the input alignment differs.
  - Both files started empty. The old 26-trace `traces.npz`, the previous aptgan outputs and the 9 raw uploads were moved to `server/backups/before_fixed_unfixed_split_2026-12-06/`.
- **Command-line sender:** `send_session.py` posts a saved session folder the same way the app does.

## 9. What we found once real recordings went through it

In the order we hit them:

1. **The phone stops recording when it's locked.**
   - The first three indoor walks had gaps of 63 s, 15 s and 34 s, each starting about 4.4 s after pressing record.
   - Each walk only had 10–13 s of real data.
   - The server bridged each gap with a straight line, so RoNIN produced long, smooth fake curves.
   - Fix: keep the screen on. A server-side gap check would catch this automatically.
2. **Outdoor and apartment-complex walks looked mostly right** once the screen stayed on.
3. **Edge artifacts from aptgan on real-sized canvases.**
   - Cause: the generator's first and last layers mirror whatever is at the canvas edge back inward, and the canvas was much smaller and more crowded than the 256 px training crops.
   - Fix: add 48 px (9.6 m) of empty space around the input, run the model, and keep 16 px (3.2 m) of it in the output. The stripes are gone.
4. **The map gets *worse* as more traces are added.**
   - At 5 traces there's a clear obstacle in the middle; by 27 the inside has filled in to almost all walkable.
   - Each badly drifted trace cuts through empty space, and aptgan reads that as floor.
5. **Aligning on a single point was biased.**
   - Each trace was rotated so its position at 2 m from the start pointed straight ahead.
   - But RoNIN's heading swings 20–60° during the first few seconds of a walk, so that point landed on the swing: after alignment, traces were ~22° off on average with a ~16° spread, mostly to the same side.
   - Fix: fit a line to the 1–5.5 m stretch along the yellow parking line. Now ~3° off with a 6° spread. Clearer paths, but still no real obstacles.
6. **Drift measured on real walks** (walks that ended back at the door, scaled to 10 min of walking, rest pauses excluded):
   - Best (the three longest walks, 2.5–4 min): **4.6–6.1 m per 10 min**.
   - Median: **16 m per 10 min**. Worst: 30–55.
   - Even the best is **1.5–2× over the ~3 m requirement from training.**
7. **The "walkable" map is basically trace coverage widened by ~5 m.**
   - Overlap between the 0.6 cut-out and "within ~5 m of any trace": 0.89 at 5 traces, 0.92 at 15, 0.92 at 27.
   - Inside that band about 93% is walkable; outside it, about 3%.
   - At real drift levels aptgan falls back to its safest answer: "near where people walked = floor".
8. **The pool wasn't found.**
   - Rest marks at the pool fence formed a filled blob about 20×20 m, not a ring, because each point is ~4–5 m off at that distance.
   - Cleanup attempts were inconclusive, and both would bias the result:
     - **Overlap-based rotation:** rotates traces to agree with each other, but pulls them onto the busiest corridor.
     - **Consensus trimming:** cuts traces where they leave the group (`server/trim_drift.py`, `?trim=1`, off by default). It jumped around depending on the trace count and showed an obstacle in the wrong place.
   - Both also throw away areas only one or two people walked, and with this little data that's real coverage. **Stopped here on purpose.**

9. **Last "for funsies" test: the drift-10 aptgan and wallgan on the 27 traces.**
   - Hypothesis: a model trained on more drift than the data has does better.
   - Result: it just widened the "coverage + buffer" band from 5 m to 7.5 m. wallgan on top added a grey haze and stripes and removed the few walls left. Still no pool.
   - The "train above the test drift" effect only holds for small gaps (training at 4.5–5 beats 3), not at 10.
10. **A Kalman filter with the compass (Dec 5–6).** Prompted by a Kalman filter explainer (bzarg.com, "How a Kalman filter works, in pictures").
    - **Idea:** a Kalman filter blends a prediction with an independent measurement. Smoothing RoNIN positions alone can't remove drift, because there is nothing independent to correct against. The magnetometer is the one independent heading reference the app already records (`mag_cal_x/y/z`).
    - **Setup:** 9 apartment walks (~17 min), with an aerial photo of the site as rough truth.
      - Rotate the magnetic field into RoNIN's frame. That gives where north sits in that frame.
      - 1-D Kalman filter on that angle (predict: the frame slowly creeps; update: the compass reading).
      - Gates throw out disturbed readings (|B| more than 4 µT off, or more than 3σ from the estimate). Cars and the fence cause short spikes; 74–84% of readings are clean.
    - **Finding 1: the phone's heading frame barely drifts** (2–13° over a whole walk). Tracking that creep moves endpoints only 0.2–3.6 m, so heading drift is *not* the main error. The rest is RoNIN's own step-length and direction errors, which a compass can't see.
    - **Finding 2: the compass fixes alignment *between* walks.**
      - Each walk's frame is rotated differently (−7° to −48° vs north), and the door line fit disagrees with the compass by ~15° per walk.
      - Compass-aligned walks agree better: 68.1% of walked metres within 2 m of another walk, vs 65.4% for the line fit.
      - Compass-aligned loops come out rectangular and follow the building grid, where the line fit skews them diagonally.
      - Blending the line fit and compass 50/50 was *worse* than either alone (61%), so the server uses the compass alone where a trace has it. The line fits still set the shared door direction, and old traces keep the line fit.
    - **Built into the server (Dec 6).**
      - The 9 walks were re-uploaded with compass headings, giving 26 traces. A 10th walk's raw data was lost; its positions are in `server/backups/`.
      - Maps of only the 9 compass walks (`?start=17`) show building-shaped holes for the first time, and the paths look much closer to the real routes. Paths still cut through walls, and the pool is still not separated.
    - **Measurement trap caught along the way:** the inserted rest pauses add thousands of identical points, which swamped a point-count agreement metric and flipped the result. Metrics have to use moving points only.
    - **Ruled out:** switching the app to iOS's `xMagneticNorthZVertical` frame. iOS would correct yaw inside the attitude itself, and near cars that can make RoNIN's input jump. Doing it after RoNIN keeps RoNIN's input clean.
11. **Fixed vs unfixed on the first 20 walks (Dec 6).** 21 walks uploaded (a duplicate upload of one walk was removed); `/draw_map?n=20` makes both maps.
    - **Fixed (compass):** loops come out rectangular. The map has a clear outer boundary and two holes, top right and near the door. 86.4% of walked metres are within 2 m of another walk.
    - **Unfixed (line fit):** walks fan out around the door, and the map is a round blob with one hole near the door. 82.9% within 2 m.
    - **Duplicate check mattered:** with the duplicate walk in, the fixed map had a third hole (lower right). It disappeared once the duplicate was removed, so that hole was coverage counted twice, not evidence.
    - **Manual observation: diagonal legs end up in the pool.**
      - Many walks go straight in, turn ~10°, and follow a diagonal path. On the map those legs look straightened and run through the pool.
      - Alignment can't straighten a bend: it rotates each walk as one rigid piece. The problem is that the whole walk is rotated wrong.
      - Measured on the 20 compass-aligned walks: the yellow-line walk-in (first 1–5.5 m) should point the same way every time. It came out anywhere from −31° to +49°, mostly within ±20° (compass vs line fit: ~20° RMS per walk).
      - A 10° turn is smaller than that per-walk error, so it gets lost. A diagonal leg from a walk that starts 15° off lands tens of metres along in the wrong place (here, the pool).

## 10. Where this lands (main message)

- **The pipeline works end to end:** phone → server → RoNIN → aptgan → map + heatmap.
- **The models work in simulation** at up to about 3–5 m of drift per 10 min. Training with drift is required, the map keeps improving up to ~100 walkers, and stage 2 adds little.
- **Real RoNIN on an iPhone drifts 4.6–55 m per 10 min:** above that limit even on the best walks.
- **So on real data the map collapses into "where people walked, plus 5 m".** The bottleneck is positioning accuracy, not the map model.

What would close the gap:
- Occasional absolute position fixes (landmarks, Wi-Fi, a known checkpoint).
- Better heading: **partly done.** The compass now aligns walks against each other (section 9, item 10), but the remaining error is RoNIN's own distance/direction error, which the compass can't see. Concrete next steps, from the diagonal-leg observation (section 9, item 11):
  - **Anchor to more than the door.** Both alignments use only the first few metres. Snapping walks to a few known landmarks passed on every walk (corners, gates) would fix rotation along the whole path, not just at the start.
  - **Correct heading during the walk, not once per walk.** The server stores one compass angle per walk. The Kalman filter already tracks the angle over time; applying it along the walk would catch RoNIN's own heading drift.
  - **Use the site's straight paths.** Paths here mostly run in a couple of directions. Snapping long straight legs to the nearest one (the building grid) would remove most of the 10–20° error. Strong assumption, so a next step, not a pre-talk fix.
- Training aptgan on heading-style drift (paths that slowly rotate and bend) instead of random-walk noise. Real error looks like the former.
- Fine-tuning RoNIN on this phone using ARKit poses as ground truth.
- Only then: multi-floor using the barometer, and the study-spot finder itself.

## TODO before the talk

- Finish the 50 recorded walks, then rerun `/draw_map` for n = 5, 10, …, 50 and recompute the drift-per-10-min and coverage-overlap numbers in section 9.
- **Figures to pull:**
  - cross-drift table as a heatmap;
  - `testing/outputs/ksweep_graph.png` and the ksweep GIFs;
  - bouncer renders;
  - the locked-phone gap example;
  - edge stripes before and after padding;
  - 2 m vs line-fit alignment;
  - real 5 → 27 trace map series (`server/aptgans_legacy/`) and the 5 → 25 compass series (now in `server/backups/before_fixed_unfixed_split_2026-12-06/aptgans/`);
  - coverage-overlap plot;
  - compass check (`kalaman/out/compass_check.png`) and before/after alignment (`kalaman/out/server_alignment_before_after.png`);
  - compass-only map `aptgan_17-26.png` (same backup folder) vs the full set;
  - fixed vs unfixed pairs from the new uploads (`server/aptgans/aptgan_<n>_fixed.png` / `_unfixed.png`), starting with `aptgan_20_*`;
  - a diagonal-leg example: one walk whose turn onto the diagonal path lands in the pool.
- New walks go to both trace files automatically; every map comes out as a fixed/unfixed pair.
