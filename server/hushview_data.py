'''
loads raw-ish recordings from the logging app, transposes them to match expected inputs from ronin
i did a little testing and you do really have to upscale to get an output thats useful

Pipeline:
    load_session(path)            -> Session (raw tables, as recorded)
    resample(session, hz)         -> uniform time grid, device-frame signals
    to_ronin_features(...)        -> (N, 6) [world gyro, world acce] at 200 Hz
    make_windows(features)        -> (M, 6, 200) batches for the ResNet

note, we convert from g to m/s^2 onboard with the logging app to match w/ andriod's sensor reporting conventioms
"""'''

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

#ronin expects 200 hz for its input format
#i played with some other numbers just to see and the output was really bad and innaccurate
ronin_hz = 200 
dimensions = ["x", "y", "z"]


@dataclass
class Session:
    name: str
    path: Path
    meta: dict
    device_motion: pd.DataFrame
    barometer: pd.DataFrame | None = None
    rest_t: np.ndarray | None = None   # boot-clock times (s) where "Mark rest" was pressed

    @property
    def duration(self) -> float:
        t = self.device_motion["t"]
        return float(t.iloc[-1] - t.iloc[0])

    def __repr__(self) -> str:
        return (f"Session({self.name!r}, {len(self.device_motion)} rows, "
                f"{self.duration:.1f}s, {self.meta.get('device_model', '?')})")

# -------- loading --------

def list_sessions(root: str | Path) -> list[Path]:
    #list all session folders
    return sorted(p.parent for p in Path(root).glob("*/device_motion.csv"))

def load_session(path: str | Path) -> Session:
    #reads one session
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}

    dm = pd.read_csv(path / "device_motion.csv")
    dm = dm.sort_values("t").drop_duplicates("t").reset_index(drop=True)

    baro = None
    if (path / "barometer.csv").exists():
        baro = pd.read_csv(path / "barometer.csv").sort_values("t").reset_index(drop=True)
        if baro.empty:
            baro = None

    return Session(name=path.name, path=path, meta=meta, device_motion=dm, barometer=baro)


def load_sessions(root: str | Path) -> list[Session]:
    return [load_session(p) for p in list_sessions(root)]

# -------- resampling --------

def time_grid(session: Session, hz: float = ronin_hz) -> np.ndarray:
    """Evenly spaced timestamps (seconds since boot) covering the recording."""
    t = session.device_motion["t"].to_numpy()
    return np.arange(t[0], t[-1], 1.0 / hz)


def resample(session: Session, hz: float = ronin_hz) -> dict[str, np.ndarray]:
    """Put device_motion on a uniform `hz` grid.

    Vectors are interpolated linearly. Orientation uses SLERP: averaging quaternion
    components does not give a valid rotation. Barometer (~1 Hz) is interpolated onto
    the same grid, holding its first/last value at the ends where it has no data.

    Returns arrays in the DEVICE frame:
        t (N,), gyro (N,3) rad/s, acce (N,3) m/s^2 incl. gravity,
        rotation (scipy Rotation of length N), pressure_kpa / rel_altitude_m (N,) if present
    """
    dm = session.device_motion
    t_src = dm["t"].to_numpy()
    t = time_grid(session, hz)

    def interp(cols: list[str]) -> np.ndarray:
        return np.column_stack([np.interp(t, t_src, dm[c].to_numpy()) for c in cols])

    gyro = interp([f"rot_{a}" for a in dimensions])
    # Android TYPE_ACCELEROMETER = linear acceleration + gravity
    acce = interp([f"user_acc_{a}" for a in dimensions]) + interp([f"grav_{a}" for a in dimensions])
    rotation = Slerp(t_src, Rotation.from_quat(dm[["qx", "qy", "qz", "qw"]].to_numpy()))(t)

    out = {"t": t, "gyro": gyro, "acce": acce, "rotation": rotation}

    if session.barometer is not None:
        b = session.barometer
        out["pressure_kpa"] = np.interp(t, b["t"].to_numpy(), b["pressure_kpa"].to_numpy())
        out["rel_altitude_m"] = np.interp(t, b["t"].to_numpy(), b["rel_altitude_m"].to_numpy())
    return out


# -------- RoNIN input --------

def to_ronin_features(session: Session, hz: float = ronin_hz) -> tuple[np.ndarray, np.ndarray]:
    """RoNIN's input: gyro and acceleration rotated into the gravity-aligned world frame,
    stacked as [gyro_x, gyro_y, gyro_z, acce_x, acce_y, acce_z] (same order as RoNIN's
    data_glob_speed.py). Returns (t (N,), features (N, 6) float32)."""
    r = resample(session, hz)
    glob_gyro = r["rotation"].apply(r["gyro"])
    glob_acce = r["rotation"].apply(r["acce"])
    return r["t"], np.hstack([glob_gyro, glob_acce]).astype(np.float32)


#defaults for window and step set as the expected constants for RoNIN
def make_windows(features: np.ndarray, window: int = 200,
                 step: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Slice (N, 6) features into overlapping windows shaped for the ResNet: (M, 6, window).

    Also returns the index (into the 200 Hz grid) of each window's first sample, so
    predictions can be matched back to timestamps.
    """
    n = len(features)
    if n < window:
        raise ValueError(f"recording has {n} samples at 200 Hz, need at least {window}")
    starts = np.arange(0, n - window + 1, step)
    windows = np.stack([features[s:s + window].T for s in starts])
    return windows, starts
