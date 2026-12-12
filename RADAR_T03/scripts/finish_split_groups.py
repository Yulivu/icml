#!/usr/bin/env python3
"""Wait for workers on different GPUs, repair gaps per group, then finalize.

S lives on one physical GPU and E1 on another (E1 needs far more device memory
than the crowded card has free), so repair has to spawn each group as its own
subprocess with its own CUDA_VISIBLE_DEVICES instead of running in-process.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from radar_t03.aggregate import EXPECTED_BATCHES, REFERENCES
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
    parser.add_argument("--wait-pids", type=int, nargs="*", default=[])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--group-gpu",
        nargs="+",
        required=True,
        metavar="GROUP=INDEX",
        help="Physical CUDA_VISIBLE_DEVICES value for each group, e.g. S=0 E1=1",
    )
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()

    mapping = {}
    for item in args.group_gpu:
        group, _, gpu = item.partition("=")
        if not group or not gpu:
            raise SystemExit(f"bad --group-gpu entry: {item}")
        mapping[group] = gpu

    remaining = set(args.wait_pids)
    while remaining:
        remaining = {pid for pid in remaining if _alive(pid)}
        if remaining:
            time.sleep(30)
    print("all observed workers exited", flush=True)

    skipped = _skipped(args.run_dir)
    repo = Path(__file__).resolve().parents[1]

    def spawn_repair(group: str) -> int:
        visibility = mapping.get(group)
        if visibility is None:
            raise SystemExit(f"no GPU mapping for {group}")
        env = os.environ.copy()
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "CUDA_VISIBLE_DEVICES": visibility,
                "PYTHONPATH": str(repo / "src"),
            }
        )
        stamp = time.strftime("%H%M%S")
        with (args.run_dir / f"repair_{group}_{stamp}.log").open("w") as log:
            return subprocess.call(
                [
                    sys.executable,
                    "scripts/run_t03.py",
                    "--data-root",
                    str(args.data_root),
                    "--run-dir",
                    str(args.run_dir),
                    "--device-index",
                    str(args.device_index),
                    "group",
                    "--group",
                    group,
                ],
                cwd=repo,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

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
            code = spawn_repair(group)
            print(f"repair {group} exited {code}", flush=True)

    summary = {
        group: {
            problem: len(list((args.run_dir / "raw" / problem / group).glob("batch_*.npz")))
            for problem in REFERENCES
        }
        for group in ("S", "E1", "E2")
    }
    print(f"batches: {json.dumps(summary)}", flush=True)
    finalize(args.run_dir, reason="split-GPU workers finished, gaps repaired, skipped groups recorded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
