"""Shared bits for the Kalman experiments: run RoNIN on a session folder and get the compass.

Everything here works on the raw session folders in kalaman/traces (device_motion.csv has
mag_cal_x/y/z + mag_cal_accuracy alongside the RoNIN inputs).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

SERVER = Path(__file__).resolve().parent.parent / "server"
sys.path.insert(0, str(SERVER))

from hushview_data import load_session, to_ronin_features, make_windows, resample  # noqa: E402
from model_resnet1d import ResNet1D, BasicBlock1D, FCOutputModule  # noqa: E402

TRACE_DIR = Path(__file__).resolve().parent / "traces"


def sessions() -> list[Path]:
    """unique session folders ('... 2' copies are byte-identical duplicates)"""
    return sorted(p for p in TRACE_DIR.iterdir()
                  if p.is_dir() and not p.name.endswith(" 2") and (p / "device_motion.csv").exists())


_ronin = None


def ronin():
    global _ronin
    if _ronin is None:
        m = ResNet1D(6, 2, BasicBlock1D, [2, 2, 2, 2], base_plane=64, output_block=FCOutputModule,
                     kernel_size=3, fc_dim=512, in_dim=200 // 32 + 1, dropout=0.5, trans_planes=128)
        ck = torch.load(SERVER / "checkpoint_gsn_latest.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state_dict"])
        _ronin = m.eval()
    return _ronin


@torch.no_grad()
def run_session(path: Path) -> dict:
    """RoNIN velocities at 20 Hz (arbitrary-yaw world frame) + compass, same as the server does.

    Returns t (M,), vel (M,2) m/s, north (M,) angle of magnetic north in the RoNIN frame (rad),
    field (M,) horizontal field strength µT, total (M,) |B| µT, acc (M,) mag_cal_accuracy,
    rest_t boot times of rest marks.
    """
    s = load_session(path)
    t, feat = to_ronin_features(s)
    win, starts = make_windows(feat)
    vel = ronin()(torch.from_numpy(win)).numpy().astype(np.float64)
    tw = t[starts + win.shape[-1] - 1]

    dm = s.device_motion
    q = dm[["qx", "qy", "qz", "qw"]].to_numpy()
    m_dev = dm[["mag_cal_x", "mag_cal_y", "mag_cal_z"]].to_numpy()
    m_w = Rotation.from_quat(q).apply(m_dev)           # field in the same world frame RoNIN sees
    td = dm["t"].to_numpy()
    # interpolate the field vector (not the angle) onto the window times
    mw = np.column_stack([np.interp(tw, td, m_w[:, k]) for k in range(3)])
    acc = np.interp(tw, td, dm["mag_cal_accuracy"].to_numpy())

    meta = s.meta
    ticks = meta.get("rest_ticks") or []
    rest_t = np.sort(dm["t"].to_numpy()[[k for k in ticks if k < len(dm)]]) if ticks else np.array([])
    return {"name": path.name, "t": tw, "vel": vel, "north": np.arctan2(mw[:, 1], mw[:, 0]),
            "field": np.hypot(mw[:, 0], mw[:, 1]), "total": np.linalg.norm(mw, axis=1),
            "acc": acc, "rest_t": rest_t}


def rot2(a):
    """(N,) angles -> (N,2,2) rotation matrices"""
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def integrate(vel, hz=20):
    return np.concatenate([[[0.0, 0.0]], np.cumsum(vel / hz, axis=0)])[:-1]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
