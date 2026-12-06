"""Compass heading for a trace, measured after RoNIN, so RoNIN's input is untouched.

RoNIN works in the phone's attitude frame (xArbitraryCorrectedZVertical), whose yaw is arbitrary
per recording. That is why every trace needs to be rotated into a shared "door frame" before mapping.
The door line fit (drawmap_supp.line_heading) does that from the first ~5.5 m of path alone.

The recordings also carry the calibrated magnetometer (device_motion.csv mag_cal_x/y/z). Rotating
it into the same attitude frame tells us where magnetic north sits in RoNIN's frame:

    north_k = angle of the horizontal field at RoNIN sample k          (rad, RoNIN frame)

The frame barely creeps within a walk (2-13 deg over 1-3 min on the 2026-12-05 walks), so one
constant angle per trace is kept. Disturbed readings (cars, fences) are gated out by a 1-D Kalman
filter (see kalaman/kalman_heading.py and kalaman/FINDINGS.md):

    predict  P += Q * dt                         (frame creep)
    update   only if |B| is within B_GATE of the walk's median field and the innovation is
             within INNOV_GATE sigmas; K = P / (P + R); theta += K * innovation

The stored value is the circular mean of the readings the filter accepted. drawmap_supp combines
it with the line fit when the traces are aligned.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

MAG_COLS = ["mag_cal_x", "mag_cal_y", "mag_cal_z"]

Q_DEG_PER_S = 0.5       # frame creep allowed (deg / sqrt(s))
R_DEG = 15.0            # compass noise on one clean reading (deg)
B_GATE = 4.0            # uT: skip readings whose |B| is further than this from the walk's median
INNOV_GATE = 3.0        # sigmas: skip readings the filter disagrees with by more than this
MIN_USED_FRAC = 0.3     # fewer clean readings than this: no compass heading for the trace


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def circmean(a, w=None):
    return float(np.angle(np.sum((1 if w is None else w) * np.exp(1j * np.asarray(a)))))


def north_in_frame(dm: pd.DataFrame, t: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Angle of magnetic north in the attitude frame and |B| (uT), at times t.

    dm is device_motion as recorded (sorted by t). Returns None when the magnetometer columns
    are missing or never calibrated.
    """
    if not set(MAG_COLS) <= set(dm.columns):
        return None
    acc = dm["mag_cal_accuracy"].to_numpy() if "mag_cal_accuracy" in dm.columns else np.zeros(len(dm))
    ok = np.isfinite(dm[MAG_COLS].to_numpy()).all(axis=1) & (acc >= 0)
    if ok.sum() < 10:
        return None
    d = dm[ok]
    m_w = Rotation.from_quat(d[["qx", "qy", "qz", "qw"]].to_numpy()).apply(d[MAG_COLS].to_numpy())
    td = d["t"].to_numpy()
    mw = np.column_stack([np.interp(t, td, m_w[:, k]) for k in range(3)])   # interpolate vectors, not angles
    return np.arctan2(mw[:, 1], mw[:, 0]), np.linalg.norm(mw, axis=1)


def gate_readings(t, z, total, q_deg=Q_DEG_PER_S, r_deg=R_DEG, b_gate=B_GATE, innov_gate=INNOV_GATE):
    """Forward Kalman pass over the north readings; returns which readings it accepted."""
    n = len(z)
    dt = np.diff(t, prepend=t[0])
    Q = np.radians(q_deg) ** 2 * dt
    R = np.radians(r_deg) ** 2
    clean = np.abs(total - np.median(total)) <= b_gate

    first = clean & (t - t[0] < 10)
    seed = z[first] if first.any() else z[clean] if clean.any() else z
    x, P = circmean(seed), np.radians(30) ** 2
    used = np.zeros(n, bool)
    for k in range(n):
        P += Q[k]
        nu = wrap(z[k] - x)
        if clean[k] and nu * nu <= innov_gate ** 2 * (P + R):
            K = P / (P + R)
            x += K * nu
            P *= 1 - K
            used[k] = True
    return used


def compass_north(dm: pd.DataFrame, t: np.ndarray) -> dict | None:
    """One north angle (rad, RoNIN frame) for a trace whose RoNIN samples are at times t.

    Returns {"north": rad, "used_frac": share of readings accepted} or None (no usable compass).
    """
    got = north_in_frame(dm, t)
    if got is None:
        return None
    z, total = got
    used = gate_readings(t, z, total)
    if used.mean() < MIN_USED_FRAC:
        return None
    return {"north": circmean(z[used]), "used_frac": float(used.mean())}
