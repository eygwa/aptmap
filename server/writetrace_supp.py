"""Helpers for the /write_trace route: parsing the request body and saving traces."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hushview_data import Session

TRACES_PATH = Path(__file__).parent / "traces.npz"

DEVICE_MOTION_COLS = {"t", "qx", "qy", "qz", "qw",
                      "rot_x", "rot_y", "rot_z",
                      "user_acc_x", "user_acc_y", "user_acc_z",
                      "grav_x", "grav_y", "grav_z"}


class BadRequest(ValueError):
    pass


def session_from_payload(body: bytes) -> Session:
    """Build a Session from a /write_trace request body.

    Protocol (JSON, UTF-8):
        {
          "name":          str,            optional, label for the recording
          "meta":          object,         optional, contents of meta.json
          "device_motion": str,            required, device_motion.csv text (with header)
          "barometer":     str | null      optional, barometer.csv text (with header)
        }

    Mirrors hushview_data.load_session, just reading the CSVs from strings instead of disk.
    """
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise BadRequest(f"body is not valid JSON: {e}")
    if not isinstance(payload, dict) or not isinstance(payload.get("device_motion"), str):
        raise BadRequest("body must be a JSON object with a 'device_motion' CSV string")

    dm = pd.read_csv(io.StringIO(payload["device_motion"]))
    missing = DEVICE_MOTION_COLS - set(dm.columns)
    if missing:
        raise BadRequest(f"device_motion is missing columns: {sorted(missing)}")
    dm = dm.sort_values("t").drop_duplicates("t").reset_index(drop=True)

    baro = None
    if isinstance(payload.get("barometer"), str):
        baro = pd.read_csv(io.StringIO(payload["barometer"])).sort_values("t").reset_index(drop=True)
        if baro.empty:
            baro = None

    name = str(payload.get("name") or "uploaded")
    return Session(name=name, path=Path("<upload>") / name, meta=payload.get("meta") or {},
                   device_motion=dm, barometer=baro)


def append_trace(t: np.ndarray, pos: np.ndarray) -> int:
    """Add one trace to traces.npz as trace_<i>_t / trace_<i>_pos and return its index i.

    npz files can't be appended in place, so this loads what's there and rewrites the file.
    """
    existing = {}
    if TRACES_PATH.exists():
        with np.load(TRACES_PATH) as f:
            existing = {k: f[k] for k in f.files}

    i = sum(k.endswith("_pos") for k in existing)
    existing[f"trace_{i}_t"] = t
    existing[f"trace_{i}_pos"] = pos

    # Write to a temp file and swap it in, so a crash mid-write can't corrupt the saved traces.
    tmp = TRACES_PATH.with_suffix(".tmp.npz")
    np.savez(tmp, **existing)
    tmp.replace(TRACES_PATH)
    return i
