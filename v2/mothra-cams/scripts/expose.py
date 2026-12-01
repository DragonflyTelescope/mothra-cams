#!/usr/bin/env python3
"""Poke a Pi image server by hand (for testing before the central server exists).

Examples
--------
    python scripts/expose.py b14m11 --health
    python scripts/expose.py b14m11 -e 0.01 -g 200 -o /tmp/b14m11.webp
    python scripts/expose.py 10.114.11.200 -e 5 -g 300 --circle 0.5,0.5,0.45,0.48
    python scripts/expose.py b14m11 --loop 2 -e 0.5 -g 250 --max-dim 800   # crude live view

Needs only ``requests`` (pip install requests). Camera names resolve via the
fleet IP pattern; raw IPs and host:port also work.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from pathlib import Path

import requests

PORT = 5010


def resolve(target: str) -> str:
    if target.startswith("http"):
        return target.rstrip("/")
    if m := re.fullmatch(r"b(\d{2})m(\d)(\d)", target):
        return f"http://10.1{m[1]}.{m[2]}{m[3]}.200:{PORT}"
    if m := re.fullmatch(r"b(\d{2})allsky", target):
        return f"http://10.1{m[1]}.0.100:{PORT}"
    return f"http://{target}" + ("" if ":" in target else f":{PORT}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("target", help="camera name (b14m11, b15allsky), IP, or URL")
    ap.add_argument("--health", action="store_true", help="just print /health")
    ap.add_argument("--reopen", action="store_true", help="POST /camera/reopen")
    ap.add_argument("-e", "--exposure", type=float, default=0.01, help="seconds")
    ap.add_argument("-g", "--gain", type=int, default=200)
    ap.add_argument("-b", "--bin", type=int, default=1, choices=[1, 2])
    ap.add_argument("--circle", help="cx,cy,rx,ry normalized image circle")
    ap.add_argument("--crop", help="x0,y0,x1,y1 normalized crop")
    ap.add_argument("--lo", type=float, default=0.5, help="stretch low percentile")
    ap.add_argument("--hi", type=float, default=99.8, help="stretch high percentile")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--max-dim", type=int)
    ap.add_argument("-q", "--quality", type=int, default=60)
    ap.add_argument("-o", "--out", default="frame.webp")
    ap.add_argument("--loop", type=float, help="repeat every N s (overwrites --out)")
    ap.add_argument("--stats", action="store_true", help="print full stats incl. grid")
    args = ap.parse_args()

    base = resolve(args.target)

    if args.health:
        print(json.dumps(requests.get(f"{base}/health", timeout=10).json(), indent=2))
        return 0
    if args.reopen:
        print(
            json.dumps(
                requests.post(f"{base}/camera/reopen", timeout=60).json(), indent=2
            )
        )
        return 0

    body: dict = {
        "exposure_s": args.exposure,
        "gain": args.gain,
        "bin": args.bin,
        "stretch": {"lo_pct": args.lo, "hi_pct": args.hi, "gamma": args.gamma},
        "webp_quality": args.quality,
    }
    if args.circle:
        cx, cy, rx, ry = map(float, args.circle.split(","))
        body["circle"] = {"cx": cx, "cy": cy, "rx": rx, "ry": ry}
    if args.crop:
        x0, y0, x1, y1 = map(float, args.crop.split(","))
        body["crop"] = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
    if args.max_dim:
        body["max_dim"] = args.max_dim

    while True:
        t0 = time.time()
        r = requests.post(f"{base}/expose", json=body, timeout=args.exposure + 60)
        if r.status_code != 200:
            print(f"HTTP {r.status_code}: {r.text}", file=sys.stderr)
            if not args.loop:
                return 1
        else:
            d = r.json()
            data = base64.b64decode(d.pop("webp_b64"))
            Path(args.out).write_bytes(data)
            st = d["stats"]
            if not args.stats:
                st.pop("grid")
            print(
                f"{d['camera_model']} exp={d['exposure_s']}s gain={d['gain']} bin={d.get('bin', 1)} "
                f"raw={d['raw_shape']} out={d['out_shape']} {len(data) / 1024:.0f} KB "
                f"p50={st['p50']:.0f} p99={st['p99']:.0f} sat={st['saturated_frac']:.4f} "
                f"T={d['sensor_temp_c']} timings={d['timings_ms']} "
                f"rtt={time.time() - t0:.2f}s -> {args.out}"
            )
            if args.stats:
                print(json.dumps(st))
        if not args.loop:
            return 0
        time.sleep(max(0.0, args.loop - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
