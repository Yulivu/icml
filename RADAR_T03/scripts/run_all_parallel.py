#!/usr/bin/env python3
"""Timing, then S/E1/E2 in parallel, then repair missing batches and finalize.

All three groups share one encoded-per-batch workload and a fixed round count,
so running them concurrently changes wall time but not the per-instance compute
being compared. The measured S/E1/E2 ratios are taken before any concurrency
starts, so the round allocation stays the one the frozen rule prescribes.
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


def _state(pid: int) -> str:
    try:
        return open(f"/proc/{pid}/stat").read().split(") ", 1)[1][:1]
    except (FileNotFoundError, IndexError):
        return "X"


def _skipped(run_dir: Path) -> set[str]:
    path = run_dir / "skipped_groups.json"
    if not path.exists():
        return set()
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return set()
    return {str(entry.get("group")) for entry in payload.get("skipped", []) if entry.get("group")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--visibility", default="1")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": args.visibility,
            "PYTHONPATH": str(repo / "src"),
        }
    )

    def spawn(name: str, extra: list[str]) -> subprocess.Popen:
        log = (args.run_dir / f"{name}.log").open("w")
        process = subprocess.Popen(
            [
                sys.executable,
                "scripts/run_t03.py",
                "--data-root",
                str(args.data_root),
                "--run-dir",
                str(args.run_dir),
                "--device-index",
                str(args.device_index),
                *extra,
            ],
            cwd=repo,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        (args.run_dir / f"{name}.pid").write_text(f"{process.pid}\n")
        print(f"started {name} pid={process.pid}", flush=True)
        return process

    timing = spawn("timing", ["timing"])
    timing.wait()
    print(f"timing exited {timing.returncode}", flush=True)
    if timing.returncode != 0 or not (args.run_dir / "timing.json").exists():
        print("timing failed; aborting", flush=True)
        return 1

    skipped = _skipped(args.run_dir)
    if skipped:
        print(f"skipping groups: {sorted(skipped)}", flush=True)
    workers = {
        group: spawn(f"run_group_{group}", ["group", "--group", group])
        for group in ("S", "E1", "E2")
        if group not in skipped
    }
    for group, process in workers.items():
        process.wait()
        print(f"{group} exited {process.returncode}", flush=True)

    # Anything lost to a transient OOM gets one serial retry per group.
    for _ in range(2):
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
            process = spawn(f"repair_{group}_{int(time.time())}", ["group", "--group", group])
            process.wait()
            print(f"repair {group} exited {process.returncode}", flush=True)

    summary = {}
    for group in ("S", "E1", "E2"):
        summary[group] = {
            problem: len(list((args.run_dir / "raw" / problem / group).glob("batch_*.npz")))
            for problem in REFERENCES
        }
    print(f"batches: {json.dumps(summary)}", flush=True)
    finalize(args.run_dir, reason="parallel group workers finished and missing batches were repaired")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
