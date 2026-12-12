#!/usr/bin/env python3
"""Stop one exact T03 run PID at its frozen single-card-hour deadline."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    args = parser.parse_args()

    budget = json.loads(args.budget.read_text())
    deadline = float(budget["start_epoch"]) + float(budget["limit_hours"]) * 3600
    while time.time() < deadline:
        try:
            os.kill(args.pid, 0)
        except ProcessLookupError:
            return 0
        time.sleep(15)
    try:
        os.kill(args.pid, signal.SIGTERM)
    except ProcessLookupError:
        return 0
    payload = {
        "pid": args.pid,
        "stopped_epoch": time.time(),
        "deadline_epoch": deadline,
        "reason": "12 single-card-hour limit",
    }
    args.stop_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
