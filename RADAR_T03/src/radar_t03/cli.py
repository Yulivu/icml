"""Command-line entry points for RADAR T03."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .data import load_runtime, problem_specs
from .eas_bridge import RadarEASRunner
from .experiment import (
    run,
    run_g_benchmark,
    run_group_worker,
    run_s_variant_timing,
    run_timing_benchmark,
)
from .runtime import seed_everything
from .search import official_greedy, sampling_rounds


def smoke(data_root: Path, device_index: int, batch_size: int) -> dict:
    seed_everything(0)
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    results = {}
    for problem, spec in problem_specs(data_root).items():
        runtime = load_runtime(spec, batch_size=batch_size, device=device)
        batch = next(iter(runtime.loader))
        greedy = official_greedy(runtime, batch_size)
        sampling_started = time.perf_counter()
        sampling = sampling_rounds(runtime, batch, rounds=1)
        sampling_seconds = time.perf_counter() - sampling_started
        eas = {}
        for group in ("E1", "E2"):
            started = time.perf_counter()
            runner = RadarEASRunner(kind=group, runtime=runtime, template_batch=batch)
            trajectory = runner.run_batch(batch, rounds=1)
            eas[group] = {
                "seconds": time.perf_counter() - started,
                "mean_cost": float(trajectory[-1].mean()),
            }
        results[problem] = {
            "greedy_cost": greedy["mean_cost"],
            "sampling_cost": float(sampling[-1].mean()),
            "sampling_seconds": sampling_seconds,
            "eas": eas,
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke_parser = subparsers.add_parser("smoke")
    smoke_parser.add_argument("--batch-size", type=int, default=8)
    subparsers.add_parser("g")
    subparsers.add_parser("timing")
    subparsers.add_parser("timing_cacheds")
    subparsers.add_parser("run")
    group_parser = subparsers.add_parser("group")
    group_parser.add_argument("--group", choices=("S", "E1", "E2"), required=True)
    group_parser.add_argument(
        "--s-mode",
        choices=("recache", "cached"),
        default="recache",
        help="recache = re-encode every round (old S); cached = encode once per batch",
    )
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "smoke":
        payload = smoke(args.data_root, args.device_index, args.batch_size)
    elif args.command == "g":
        payload = run_g_benchmark(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
        )
    elif args.command == "timing":
        payload = run_timing_benchmark(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
        )
    elif args.command == "timing_cacheds":
        payload = run_s_variant_timing(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
        )
    elif args.command == "group":
        payload = run_group_worker(
            data_root=args.data_root,
            run_dir=args.run_dir,
            group=args.group,
            device_index=args.device_index,
            s_mode=args.s_mode,
        )
    else:
        payload = run(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
        )
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
