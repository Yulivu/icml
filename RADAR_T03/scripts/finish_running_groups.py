#!/usr/bin/env python3
"""Wait for already-running group workers, repair gaps, then finalize.

Used when a group has to be dropped mid-flight (for example a diverging
EAS-Lay run): the live workers keep going untouched, missing batches of the
remaining groups are redone one group at a time, and the skipped group is
recorded as not_run instead of being respawned.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from radar_t03.aggregate import EXPECTED_BATCHES, REFERENCES
from radar_t03.experiment import run_group_worker
from radar_t03.finalize import finalize


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1]
    except (FileNotFoundError, IndexError):
        return False
    return not stat.startswith("Z")


def _skipped(run_dir: Path) -> set[str]:
    path = run_dir / "skipped_groups.json"
    if not path.exists():
        return set()
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return set()
    return {str(e.get("group")) for e in payload.get("skipped", []) if e.get("group")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pids", type=int, nargs="+", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()

    remaining = set(args.pids)
    while remaining:
        remaining = {pid for pid in remaining if _alive(pid)}
        if remaining:
            time.sleep(30)

    skipped = _skipped(args.run_dir)
    for _ in range(3):
        gaps = {}
        for group in ("S", "E1", "E2"):
            if group in skipped:
                continue
            short = [
                problem
                for problem in REFERENCES
                if len(list((args.run_dir / "raw" / problem / group).glob("batch_*.npz"))) < EXPECTED_BATCHES
            ]
            if short:
                gaps[group] = short
        if not gaps:
            break
        print(f"repairing {gaps}", flush=True)
        for group in gaps:
            run_group_worker(
                data_root=args.data_root,
                run_dir=args.run_dir,
                group=group,
                device_index=args.device_index,
            )

    summary = {
        group: {
            problem: len(list((args.run_dir / "raw" / problem / group).glob("batch_*.npz")))
            for problem in REFERENCES
        }
        for group in ("S", "E1", "E2")
    }
    print(f"batches: {json.dumps(summary)}", flush=True)
    finalize(args.run_dir, reason="finished live workers, repaired gaps, recorded skipped groups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
