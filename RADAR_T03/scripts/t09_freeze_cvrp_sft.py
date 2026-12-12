#!/usr/bin/env python3
"""Freeze the active CVRP SFT at a retained checkpoint without overwriting it."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--marker", type=Path, required=True)
    args = parser.parse_args()
    if args.marker.exists():
        print(args.marker.read_text())
        return
    valid = []
    for path in args.output_dir.glob("checkpoint-*"):
        try:
            step = int(path.name.removeprefix("checkpoint-"))
            required = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt")
            if all((path / name).is_file() for name in required):
                state = json.loads((path / "trainer_state.json").read_text())
                if int(state["global_step"]) == step:
                    valid.append((step, path))
        except (ValueError, OSError, KeyError, json.JSONDecodeError):
            continue
    valid.sort()
    if not valid:
        raise RuntimeError("no complete CVRP SFT checkpoint")
    proc = Path("/proc") / str(args.pid)
    running = proc.exists()
    if running:
        cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        expected = f"--output-dir {args.output_dir} "
        if "t09_sft_standard.py" not in cmd or "--problem cvrp " not in cmd or expected not in cmd:
            raise RuntimeError("CVRP PID does not match the expected training command")
        os.kill(args.pid, signal.SIGTERM)
        chosen = valid[-1][1]
        decision = "terminated_at_deadline"
    else:
        run_file = args.output_dir / "run.json"
        run = json.loads(run_file.read_text()) if run_file.exists() else {}
        finished = "train_result" in run and (args.output_dir / "adapter_model.safetensors").is_file()
        chosen = args.output_dir if finished else valid[-1][1]
        decision = "already_complete" if finished else "already_stopped"
    result = {
        "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "decision": decision,
        "pid": args.pid,
        "adapter": str(chosen),
        "latest_complete_checkpoint": str(valid[-1][1]),
        "checkpoint_step": valid[-1][0],
    }
    args.marker.parent.mkdir(parents=True, exist_ok=True)
    with args.marker.open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
