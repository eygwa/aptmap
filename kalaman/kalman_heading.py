"""Kalman filter on RoNIN's heading, using the phone's magnetometer as the measurement.

The phone's attitude frame (xArbitraryCorrectedZVertical) has an arbitrary yaw that can creep.
RoNIN outputs velocity in that frame. Rotating the measured magnetic field into the same frame
gives, at every RoNIN sample, the angle where magnetic north sits in that frame:

    z_k = theta_k + noise,     theta = offset between RoNIN frame and north

Model (1-D, the article's filter with F = 1, H = 1, no control input):
    predict  theta_k = theta_{k-1}             P += Q    (Q: how fast the frame can creep)
    update   K = P / (P + R),  theta += K * wrap(z - theta),  P *= (1 - K)

Disturbances (cars, the pool fence, rebar) bend the field. They show up as |B| far from the local
earth field (~46 uT here) and as innovations far outside the filter's own uncertainty, so a
measurement is skipped when either gate trips. An RTS smoother pass (offline: we have the whole
walk) then lets later clean readings correct earlier ones.

Output: velocities rotated into a north-up frame (x = east, y = north), so every walk shares one
frame and no door-frame line fit is needed.
"""
from __future__ import annotations

import numpy as np

from kf_lib import wrap

Q_DEG_PER_S = 0.5       # frame creep allowed (deg / sqrt(s))
R_DEG = 15.0            # compass noise on a clean reading (deg)
B_EARTH = None          # None: use the walk's median |B|
B_GATE = 4.0            # uT: skip readings whose |B| is further than this from the earth field
INNOV_GATE = 3.0        # sigmas: skip readings that disagree with the filter by more than this


def kalman_offset(t, z, total, q_deg=Q_DEG_PER_S, r_deg=R_DEG, b_gate=B_GATE,
                  innov_gate=INNOV_GATE, smooth=True):
    """theta (N,) north-offset estimate in the RoNIN frame, P (N,), used (N,) bool."""
    n = len(z)
    dt = np.diff(t, prepend=t[0])
    Q = np.radians(q_deg) ** 2 * dt
    R = np.radians(r_deg) ** 2
    b0 = np.median(total) if B_EARTH is None else B_EARTH
    clean = np.abs(total - b0) <= b_gate

    # start from the circular mean of the clean readings in the first 10 s (or all, if none)
    first = clean & (t - t[0] < 10)
    seed = z[first] if first.any() else z[clean] if clean.any() else z
    x = np.angle(np.mean(np.exp(1j * seed)))
    P = np.radians(30) ** 2

    xf, Pf, xp, Pp, used = (np.zeros(n) for _ in range(5))
    for k in range(n):
        P = P + Q[k]                                   # predict
        xp[k], Pp[k] = x, P
        nu = wrap(z[k] - x)
        if clean[k] and nu * nu <= innov_gate ** 2 * (P + R):
            K = P / (P + R)                            # update
            x = x + K * nu
            P = (1 - K) * P
            used[k] = 1
        xf[k], Pf[k] = x, P

    if not smooth:
        return xf, Pf, used.astype(bool)
    # Rauch-Tung-Striebel backward pass (F = 1)
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(n - 2, -1, -1):
        C = Pf[k] / Pp[k + 1]
        xs[k] = xf[k] + C * wrap(xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + C * C * (Ps[k + 1] - Pp[k + 1])
    return xs, Ps, used.astype(bool)


def to_north(vel, theta):
    """rotate RoNIN-frame velocities so magnetic north is +y (theta = north's angle in that frame)"""
    a = np.pi / 2 - theta
    c, s = np.cos(a), np.sin(a)
    return np.column_stack([c * vel[:, 0] - s * vel[:, 1], s * vel[:, 0] + c * vel[:, 1]])
