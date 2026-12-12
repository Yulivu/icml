#!/usr/bin/env python3
"""Re-time EAS with amortized encoding, drop stale EAS batches, rerun, finalize.

Corrected timing charges the one-off encoder to each EAS group's round budget
instead of to every single iteration. That changes the affordable EAS round
count, so previously written E1/E2 trajectories no longer share S's horizon.
They are deleted; S trajectories are kept because its round measure is unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from radar_t03.aggregate import EXPECTED_BATCHES, REFERENCES, eas_round_allocation
from radar_t03.finalize import finalize


def _alive(pid: int) -> bool:
    # A killed child stays a zombie until reaped, and os.kill(pid, 0) keeps
    # succeeding on it, so check the process state as well.
    try:
        stat = open(f"/proc/{pid}/stat").read().split(") ", 1)[1]
    except (FileNotFoundError, IndexError):
        return False
    return not stat.startswith("Z")


def _wait(pid: int) -> None:
    # Non-positive means "nothing to wait for"; PID 1 is init and never exits.
    if pid <= 1:
        return
    while _alive(pid):
        time.sleep(30)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-pid", type=int, required=True)
    parser.add_argument("--stale-pids", type=int, nargs="*", default=[])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--visibility", default="1")
    args = parser.parse_args()

    _wait(args.timing_pid)
    for pid in args.stale_pids:
        _wait(pid)

    timing_path = args.run_dir / "timing.json"
    if not timing_path.exists():
        print("timing.json missing; aborting", flush=True)
        return 1
    timing = json.loads(timing_path.read_text())
    missing_definition = [
        problem
        for problem, entry in timing["timing"].items()
        if "timing_definition" not in entry or "eas_encoding_seconds" not in entry
    ]
    if missing_definition:
        print(f"timing.json uses the old definition for {missing_definition}; aborting", flush=True)
        return 1

    # Recompute the allocation from the stored medians so the frozen rule is
    # applied by the current code, not by whatever the timing process imported.
    for problem, entry in timing["timing"].items():
        allocation = eas_round_allocation(
            entry["median_seconds"],
            entry.get("eas_encoding_seconds", {}),
            base_rounds=200,
        )
        if allocation["eas_rounds"] != entry["eas_rounds"]:
            print(
                f"{problem}: rounds {entry['eas_rounds']} -> {allocation['eas_rounds']}",
                flush=True,
            )
        entry["r1"] = allocation["r1"]
        entry["r2"] = allocation["r2"]
        entry["eas_rounds"] = allocation["eas_rounds"]
        entry["budget_seconds"] = allocation["budget_seconds"]
    timing_path.write_text(json.dumps(timing, indent=2) + "\n")

    for problem in REFERENCES:
        for group in ("E1", "E2"):
            for path in (args.run_dir / "raw" / problem / group).glob("batch_*.npz"):
                path.unlink()
    print("deleted stale E1/E2 trajectories", flush=True)

    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": args.visibility,
            "PYTHONPATH": str(repo / "src"),
        }
    )
    for group in ("S", "E1", "E2"):
        with (args.run_dir / f"run_group_{group}.log").open("w") as log:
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
                    "group",
                    "--group",
                    group,
                ],
                cwd=repo,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        (args.run_dir / f"{group}.pid").write_text(f"{process.pid}\n")
        print(f"started {group} pid={process.pid}", flush=True)
        # wait() reaps the child, which also clears the zombie that made
        # os.kill(pid, 0) look alive forever.
        process.wait()
        print(f"{group} exited {process.returncode}", flush=True)

    for group in ("S", "E1", "E2"):
        expected = EXPECTED_BATCHES * len(REFERENCES)
        actual = sum(
            1 for problem in REFERENCES for _ in (args.run_dir / "raw" / problem / group).glob("batch_*.npz")
        )
        print(f"{group}: {actual}/{expected} batches", flush=True)

    (args.run_dir / "rounds_used.json").write_text(
        json.dumps(
            {problem: timing["timing"][problem]["eas_rounds"] for problem in REFERENCES},
            indent=2,
        )
        + "\n"
    )
    finalize(args.run_dir, reason="sequential rerun after amortized-EAS timing fix")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
