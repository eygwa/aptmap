"""Send a recorded session folder to the server's /write_trace route.

Usage:
    python3 send_session.py "../training/test_sensor_dat/walking home"
    python3 send_session.py <session_dir> --url http://localhost:8080/write_trace

Builds the JSON body described in server.session_from_payload:
    {"name", "meta", "device_motion": <csv text>, "barometer": <csv text or null>, "rest_ticks": [int]}
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


def build_payload(session_dir: Path) -> dict:
    def text(name: str) -> str | None:
        p = session_dir / name
        return p.read_text() if p.exists() else None

    device_motion = text("device_motion.csv")
    if device_motion is None:
        raise SystemExit(f"{session_dir} has no device_motion.csv")
    meta = text("meta.json")

    return {
        "name": session_dir.name,
        "meta": json.loads(meta) if meta else {},
        "device_motion": device_motion,
        "barometer": text("barometer.csv"),
        "rest_ticks": json.loads(text("rest_ticks.json") or "[]"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--url", default="http://localhost:8080/write_trace")
    args = ap.parse_args()

    body = json.dumps(build_payload(args.session_dir)).encode()
    req = urllib.request.Request(args.url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            print(resp.status, resp.read().decode())
    except urllib.error.HTTPError as e:
        print(e.code, e.read().decode(), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
