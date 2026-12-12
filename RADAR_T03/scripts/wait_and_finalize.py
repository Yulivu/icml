#!/usr/bin/env python3
"""Wait for the exact T03 run PID, then finalize if needed."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from radar_t03.finalize import finalize


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    while True:
        try:
            os.kill(args.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(30)
    if not (args.run_dir / "gates.json").exists():
        finalize(args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
