"""Helpers for the /write_trace route: parsing the request body and saving traces."""
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from hushview_data import Session

# HUSHVIEW_TRACES / HUSHVIEW_RAW override these (used for smoke tests against a scratch copy)
TRACES_PATH = Path(os.environ.get("HUSHVIEW_TRACES", Path(__file__).parent / "traces.npz"))
RAW_DIR = Path(os.environ.get("HUSHVIEW_RAW", Path(__file__).parent / "raw_uploads"))  # accepted bodies, gzipped


def save_raw(body: bytes, idx: int, name: str) -> Path:
    """Keep the request body that produced trace idx, so traces can be rebuilt without re-uploading."""
    import gzip
    import re
    RAW_DIR.mkdir(exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80]
    path = RAW_DIR / f"trace_{idx:03d}_{safe}.json.gz"
    path.write_bytes(gzip.compress(body))
    return path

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
          "rest_ticks":    [int]           optional, 0-based device_motion.csv row indices
                                           (header excluded) where "Mark rest" was pressed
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
    # Ticks index the CSV rows as recorded, so turn them into times before sorting/deduping.
    ticks = payload.get("rest_ticks") or []
    if not isinstance(ticks, list) or not all(isinstance(k, int) and not isinstance(k, bool) for k in ticks):
        raise BadRequest("rest_ticks must be a list of integers")
    bad = [k for k in ticks if not 0 <= k < len(dm)]
    if bad:
        raise BadRequest(f"rest_ticks out of range (device_motion has {len(dm)} rows): {bad}")
    rest_t = np.sort(dm["t"].to_numpy()[ticks]) if ticks else None

    dm = dm.sort_values("t").drop_duplicates("t").reset_index(drop=True)

    baro = None
    if isinstance(payload.get("barometer"), str):
        baro = pd.read_csv(io.StringIO(payload["barometer"])).sort_values("t").reset_index(drop=True)
        if baro.empty:
            baro = None

    name = str(payload.get("name") or "uploaded")
    return Session(name=name, path=Path("<upload>") / name, meta=payload.get("meta") or {},
                   device_motion=dm, barometer=baro, rest_t=rest_t)


PAUSE_MIN_S, PAUSE_MAX_S = 60.0, 600.0   # each rest lasts 1-10 minutes


def insert_pauses(t: np.ndarray, pos: np.ndarray, rest_t: np.ndarray | None, hz: float,
                  rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Make the person stand still at each rest mark for a random 1-10 minutes.

    Each rest time is matched to the nearest output sample; that position is repeated for the
    pause's worth of samples at `hz`, and everything after it is pushed later by the pause length
    so timestamps stay increasing. Returns (t, pos, pauses) where pauses describes each inserted
    rest (output index in the returned arrays, and its length).
    """
    if rest_t is None or len(rest_t) == 0:
        return t, pos, []
    rng = rng or np.random.default_rng()
    dt = 1.0 / hz

    # nearest output sample for each rest; ticks before the first window / after the last clamp
    idx = np.clip(np.searchsorted(t, rest_t), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    idx = np.where(np.abs(t[prev] - rest_t) < np.abs(t[idx] - rest_t), prev, idx)

    t_parts, p_parts, pauses = [], [], []
    start, shift, out_len = 0, 0.0, 0
    for k in idx:   # sorted, since rest_t is
        n = int(round(rng.uniform(PAUSE_MIN_S, PAUSE_MAX_S) * hz))
        seg_t, seg_p = t[start:k + 1] + shift, pos[start:k + 1]
        t_parts += [seg_t, seg_t[-1] + dt * np.arange(1, n + 1)]
        p_parts += [seg_p, np.repeat(pos[k:k + 1], n, axis=0)]
        pauses.append({"index": out_len + len(seg_t) - 1, "samples": n, "minutes": round(n / hz / 60, 2)})
        out_len += len(seg_t) + n
        shift += n * dt
        start = k + 1
    t_parts.append(t[start:] + shift)
    p_parts.append(pos[start:])
    return np.concatenate(t_parts), np.concatenate(p_parts), pauses


def append_trace(t: np.ndarray, pos: np.ndarray, north: float | None = None) -> int:
    """Add one trace to traces.npz as trace_<i>_t / trace_<i>_pos and return its index i.

    north: compass north angle in the trace's RoNIN frame (heading_supp.compass_north), saved as
    trace_<i>_north. Traces without one (older uploads, no magnetometer) have no _north key and are
    aligned by the door line fit alone.

    npz files can't be appended in place, so this loads what's there and rewrites the file.
    """
    existing = {}
    if TRACES_PATH.exists():
        with np.load(TRACES_PATH) as f:
            existing = {k: f[k] for k in f.files}

    i = sum(k.endswith("_pos") for k in existing)
    existing[f"trace_{i}_t"] = t
    existing[f"trace_{i}_pos"] = pos
    if north is not None:
        existing[f"trace_{i}_north"] = np.float64(north)

    # Write to a temp file and swap it in, so a crash mid-write can't corrupt the saved traces.
    tmp = TRACES_PATH.with_suffix(".tmp.npz")
    np.savez(tmp, **existing)
    tmp.replace(TRACES_PATH)
    return i
