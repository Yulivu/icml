#!/usr/bin/env python3
"""Wait for all parallel T03 group workers, then finalize complete groups."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from radar_t03.finalize import finalize


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pids", type=int, nargs="+", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    remaining = set(args.pids)
    while remaining:
        for pid in list(remaining):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                remaining.remove(pid)
        time.sleep(30)
    if not (args.run_dir / "gates.json").exists() or not all(
        (args.run_dir / f"{group}.done").exists() for group in ("S", "E1", "E2")
    ):
        finalize(args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
