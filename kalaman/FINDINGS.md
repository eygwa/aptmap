# Kalman (compass) vs no-Kalman on the 2026-12-05 apartment walks

Data: 9 unique walks in `traces/` (the `… 2` folders are byte-identical copies). Together they are
about 17 min and 1.19 km of RoNIN path, recorded at ~100 Hz.

## What was tried

The magnetometer is the only independent heading reference in the recordings, so it is the Kalman
measurement. Rotating `mag_cal_*` into the phone's attitude frame gives the angle of magnetic north
in RoNIN's frame at every RoNIN sample.

- **Filter:** a 1-D Kalman filter on that offset (`kalman_heading.py`), followed by an RTS smoother.
- **Rejected readings:** a reading is skipped when |B| is more than 4 µT from the walk's median
  field, or when it disagrees with the filter by more than 3σ.

| Variant | How each walk is oriented |
|---|---|
| `no_kalman` | The current server pipeline: each walk is rotated by its own door-frame line fit. |
| `compass` | One constant compass offset per walk, with no filtering. |
| `kalman` | A time-varying offset from the Kalman filter and RTS smoother. |

In `compass` and `kalman` the compass decides how walks line up with each other. One shared rotation
(walk-in bearing 255°) then puts the whole set in aptgan's door frame. All three variants use the
same RoNIN velocities, the same rest pauses (fixed seed) and `server/aptgan_best.pt`.

"Truth" is hand-placed on `site_aerial.webp`:
- The start is in the gap in the far-right lot.
- The scale is ~13 px/m, from stall spacing and car length.
- A dashed polygon marks the fenced pool and courtyard.

All of these are rough, give or take a few metres.

## Findings

1. **The compass is usable.** Magnetic north is flat in RoNIN's frame for 75–84% of each walk. The
   exceptions are short spikes where |B| jumps; these are presumably cars or the fence, and the
   filter rejects them. Plot: `out/compass_check.png`.
2. **The phone's heading frame barely drifts.** Across a whole walk the filtered offset moves only
   2–13°. Following that creep moves each endpoint by just 0.2–3.6 m compared with a constant
   offset, so `kalman` ≈ `compass`. **Heading-frame drift is not where our error comes from.** The
   rest is RoNIN's own velocity error (step length and direction from the network), and a compass
   can't see that.
3. **What the compass does buy is alignment between walks.** The per-walk offset ranges from −7° to
   −48°, which is exactly what the door line fit tries to recover.
   - Compass walk-in bearings come out at 234–288° (mean ~259°). That fits "walking left" along the
     site grid, which is rotated ~15°.
   - With the compass, the north–south legs tilt with the building passages in the overlay.
   - Agreement between walks improves a little:

     | | no_kalman | compass | kalman |
     |---|---|---|---|
     | walked metres within 2 m of another walk | 64.5% | **68.1%** | 66.4% |
     | 75th-percentile distance to nearest other walk | 2.86 m | **2.47 m** | 2.78 m |
     | area covered (1 m cells) | 1054 m² | 1040 m² | 1049 m² |

4. **The pool / courtyard is still not found.** In every variant the walk-in bundle runs straight
   across the fenced core, and aptgan calls the core walkable. Ring = the 6 m band around the core:

   | | no_kalman | compass | kalman |
   |---|---|---|---|
   | share of path inside the core | 15.4% | 18.5% | 18.9% |
   | core walkable (prob ≥ 0.6) | 95% | 91% | 90% |
   | ring walkable | 84% | 89% | 90% |
   | core minus ring (mean prob) | +0.11 | +0.02 | +0.00 |

   - Without the compass, the core comes out *more* walkable than its surroundings.
   - With the compass, the core is merely as walkable as its surroundings. That is a step in the
     right direction, but there's still no hole.
   - aptgan's holes land above and left of the real core.
   - I also tried sliding, rotating and rescaling the placement to see how far each set could be
     moved off the core. The best fits all hit the edges of the search range (just pushing the
     traces away), so that check isn't meaningful and I'm not using it.

## Takeaway for the talk

A Kalman filter with the compass fixes the thing that turned out *not* to be broken: the phone's
heading frame. It does make walks line up with each other slightly better and removes the need for
the door line fit. It does not shrink RoNIN's own position error enough to reveal a ~15 × 8 m pool
from 9 short walks.

Cheap follow-up for future recordings: set `attitude_reference_frame` to `xMagneticNorthZVertical`
in the app. iOS then does this compass correction itself, and the server can skip the door-frame fit.

## Files

| File | What it is |
|---|---|
| `kf_lib.py` | Runs RoNIN on a session folder and computes the compass angle in its frame |
| `kalman_heading.py` | The filter and smoother |
| `compare.py` | The three variants → aptgan → scores (`out/compare_results.json`) |
| `render.py` | `out/compare_overlay.png`: traces, aptgan prob and the 0.6 threshold on the aerial photo |
| `placement_check.py` | Agreement between walks (`out/placement_check.json`) |

## Server update (2026-12-06 overnight)

- **Upload:** `write_trace` now works out a compass north angle for each upload after RoNIN
  (`server/heading_supp.py`). RoNIN's input is unchanged. The angle is stored as `trace_<i>_north`.
- **Raw saving:** every accepted upload body is saved gzipped to `server/raw_uploads/`.
- **Alignment:** `drawmap_supp.walkin_headings` uses the compass for traces that have it, with
  `W_COMPASS = 1.0`. The shared door direction is calibrated from the line fits. Older traces keep
  the line fit.
- **Trace set:** `traces.npz` was trimmed to the original 17 and the 9 walks re-uploaded, giving
  26 traces. The old 27-trace file is in `server/backups/`.
- **Agreement among the 9 new walks** (moving points only): 65.4% line fit, 61.0% blend, 68.1% compass.
- **Agreement with the 17 older (line-fit) traces:** 83.3% → 77.6%. Those older traces are skewed by
  the line fit; see `out/server_alignment_before_after.png`, where the compass loops come out
  rectangular.
- **Maps:** aptgan n=5/10/15 are identical to legacy, since they only contain old traces. n=20/25
  barely change (`out/aptgan_25_legacy_vs_compass.png`), and there is still no pool.
