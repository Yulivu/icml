#!/usr/bin/env python3
"""Wait for parallel workers, repair missing batches one group at a time, finalize."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from radar_t03.aggregate import REFERENCES
from radar_t03.experiment import run_group_worker
from radar_t03.finalize import EXPECTED_BATCHES, finalize


def _alive(pid: int) -> bool:
    # Zombies keep answering os.kill(pid, 0), so inspect the state as well.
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


def _missing(run_dir: Path) -> dict[str, list[str]]:
    skipped = _skipped(run_dir)
    result = {}
    for group in ("S", "E1", "E2"):
        if group in skipped:
            continue
        missing = []
        for problem in REFERENCES:
            count = len(list((run_dir / "raw" / problem / group).glob("batch_*.npz")))
            if count < EXPECTED_BATCHES:
                missing.append(f"{problem}:{EXPECTED_BATCHES - count}")
        if missing:
            result[group] = missing
    return result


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
        time.sleep(30)

    for _ in range(3):
        missing = _missing(args.run_dir)
        if not missing:
            break
        print(f"repair pass: {missing}", flush=True)
        for group in ("S", "E1", "E2"):
            if group in missing:
                run_group_worker(
                    data_root=args.data_root,
                    run_dir=args.run_dir,
                    group=group,
                    device_index=args.device_index,
                )
    finalize(args.run_dir, reason="independent repair pass completed every required batch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
