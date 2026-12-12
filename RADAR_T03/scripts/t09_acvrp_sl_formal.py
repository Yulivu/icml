#!/usr/bin/env python3
"""Run and validate the approved time-matched ACVRP W+SL comparison."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_batch(path: Path, number: int, rounds: int, data: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    demand, capacity, distance = data
    with np.load(path, allow_pickle=False) as f:
        trajectory, costs, routes, indices = (f[k] for k in ("trajectory", "costs", "routes", "instance_indices"))
        if trajectory.shape != (128, rounds) or costs.shape != (128,) or routes.shape[0] != 128:
            raise ValueError("unexpected batch dimensions")
        if not np.array_equal(indices, np.arange(128 * number, 128 * (number + 1))):
            raise ValueError("unexpected batch indices")
        if not all(np.isfinite(x).all() for x in (trajectory, costs, routes, indices)):
            raise ValueError("non-finite batch data")
        if not np.allclose(costs, trajectory[:, -1], rtol=1e-6, atol=1e-6):
            raise ValueError("final trajectory and saved cost differ")
        for idx, route, cost in zip(indices, routes, costs, strict=True):
            idx = int(idx)
            if np.any(route < -1):
                raise ValueError(f"invalid padding for instance {idx}")
            seq = [int(node) for node in route if node >= 0]
            if sorted(node for node in seq if node > 0) != list(range(1, demand.shape[1] + 1)):
                raise ValueError(f"invalid coverage for instance {idx}")
            load = 0.0
            for node in seq:
                if node == 0:
                    load = 0.0
                else:
                    load += float(demand[idx, node - 1])
                    if load > float(capacity[idx]) + 1e-5:
                        raise ValueError(f"capacity exceeded for instance {idx}")
            closed = [0, *seq] + ([] if seq and seq[-1] == 0 else [0])
            calculated = sum(float(distance[idx, a, b]) for a, b in zip(closed, closed[1:]))
            if abs(calculated - float(cost)) > 1e-4 * max(1.0, abs(float(cost))):
                raise ValueError(f"route cost mismatch for instance {idx}")


def summarize(root: Path, run_dir: Path, rounds: int, reference: Path, seconds: float) -> dict:
    trajectories = {}
    for group, directory in (("W", root / "n/W/rcvrp"), ("W+SL", run_dir / "n/W+SL/rcvrp")):
        parts, ids = [], []
        for path in sorted(directory.glob("batch_*.npz")):
            with np.load(path, allow_pickle=False) as f:
                parts.append(f["trajectory"].copy())
                ids.append(f["instance_indices"].copy())
        ids = np.concatenate(ids)
        order = np.argsort(ids)
        if not np.array_equal(ids[order], np.arange(256)):
            raise ValueError(f"{group} indices do not match")
        trajectories[group] = np.concatenate(parts)[order]
    with np.load(reference, allow_pickle=False) as f:
        refs = f["costs"][:256].astype(float)
        if not np.array_equal(f["instance_indices"][:256], np.arange(256)) or not f["feasible"][:256].all():
            raise ValueError("invalid reference alignment")
    if len(refs) != 256 or not np.isfinite(refs).all() or (refs <= 0).any():
        raise ValueError("invalid reference costs")
    rng = np.random.default_rng(20261209)
    comparisons = []
    for fraction in (0.10, 0.25, 0.50, 1.0):
        w = trajectories["W"][:, max(1, math.floor(436 * fraction)) - 1]
        sl = trajectories["W+SL"][:, max(1, math.floor(rounds * fraction)) - 1]
        delta = sl - w
        draws = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        comparisons.append({
            "fraction": fraction, "W_mean": float(w.mean()), "WSL_mean": float(sl.mean()),
            "W_gap_percent": float(((w - refs) / refs * 100).mean()),
            "WSL_gap_percent": float(((sl - refs) / refs * 100).mean()),
            "paired_difference": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
        })
    return {"instances": 256, "W_rounds": 436, "WSL_rounds": rounds, "comparisons": comparisons,
            "seconds": seconds, "bootstrap_draws": 10000, "seed": 20261209,
            "timing_caveat": "Rounds matched by separate idle-GPU timing; not direct equal-wall-time measurement."}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "code", "python", "data-root", "n-data", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    timing = root / "n/timing/acvrp_20h_sl_timing.json"
    measure = json.loads(timing.read_text())
    ratio = float(measure["w_sl_over_w"])
    rounds = int(measure["matched_rounds"])
    if not math.isfinite(ratio) or ratio <= 0 or rounds != math.floor(436 / ratio) or rounds < 1:
        raise ValueError("invalid frozen timing or round count")
    run_dir = root / "n/WSL_20h_current"
    out = run_dir / "n/W+SL/rcvrp"
    plan = root / "n/timing/acvrp_20h_formal_WSL_plan.json"
    log = root / "logs/acvrp_20h_formal_WSL.log"
    summary_path = root / "n/summary_20h_acvrp_sl_current.json"
    if any(p.exists() for p in (run_dir, plan, log, summary_path)):
        raise FileExistsError("existing W+SL artifacts; refusing duplicate launch")
    with np.load(args.n_data, allow_pickle=False) as f:
        data = tuple(f[k].copy() for k in ("demand", "capacity", "distance_matrix"))
    metadata = {
        "group": "W+SL", "instances": 256, "batch_size": 128, "workers": 16,
        "sample_count": 16, "candidate_count": 8, "rounds": rounds,
        "timing": str(timing), "timing_sha256": sha256(timing), "ratio": ratio,
        "baseline": str(root / "n/W/rcvrp"),
        "source_sha256": {str(p.relative_to(args.code)): sha256(p) for p in (
            args.code / "scripts/run_t09_n.py", args.code / "scripts/t09_acvrp_sl_formal.py",
            args.code / "scripts/t09_acvrp_sl_timing.py", args.code / "src/radar_t03/t06_search.py",
            args.code / "src/radar_t03/t09_common.py", args.code / "src/radar_t03/t09_vector.py")},
    }
    with plan.open("x") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4",
               PYTHONPATH=str(args.code / "src"))
    command = [str(args.python), str(args.code / "scripts/run_t09_n.py"), "--data-root", str(args.data_root),
               "--run-dir", str(run_dir), "--problem", "rcvrp", "--group", "W+SL", "--start", "0",
               "--count", "256", "--batch-size", "128", "--workers", "16", "--sample-count", "16",
               "--candidate-count", "8", "--rounds", str(rounds)]
    started = time.monotonic()
    with log.open("x") as handle:
        child = subprocess.Popen(command, cwd=args.code, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    print("W+SL child PID", child.pid, "rounds", rounds, "log", log, flush=True)
    validated = set()
    try:
        while True:
            status = out / "status.json"
            if status.exists():
                state = json.loads(status.read_text())
                for number in state.get("completed_batches", []):
                    number = int(number)
                    if number not in validated:
                        validate_batch(out / f"batch_{number:03d}.npz", number, rounds, data)
                        validated.add(number)
                        print("validated batch", number, flush=True)
            if child.poll() is not None:
                break
            time.sleep(5)
        if child.returncode != 0 or validated != {0, 1}:
            raise RuntimeError(f"W+SL exit {child.returncode}, validated {sorted(validated)}")
        elapsed = time.monotonic() - started
        summary = summarize(root, run_dir, rounds, args.reference, elapsed)
        with summary_path.open("x") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        row = summary["comparisons"][-1]
        report_lock = root / "l/diagnosis/overnight_queue/report.lock"
        with report_lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with (root / "RESULT.md").open("a") as handle:
                handle.write(f"\n### ACVRP W+SL time-matched run\n\n256 paired instances, W 436 rounds, "
                             f"W+SL {rounds} rounds; W {row['W_mean']:.6f}, W+SL {row['WSL_mean']:.6f}, "
                             f"paired difference {row['paired_difference']:+.6f}, bootstrap 95% CI "
                             f"{row['ci95']}; elapsed {elapsed / 3600:.2f}h. Rounds use idle-GPU "
                             f"alternating timing, not direct equal-wall-time measurement. "
                             f"Metadata `{plan}`, full summary `{summary_path}`. "
                             "No T09 group selection is made from ACVRP alone.\n")
        print("W+SL complete", json.dumps(row, sort_keys=True), "elapsed_s", elapsed, flush=True)
    except Exception:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        print("W+SL stopped on error; artifacts retained", traceback.format_exc(), flush=True)
        raise


if __name__ == "__main__":
    main()
