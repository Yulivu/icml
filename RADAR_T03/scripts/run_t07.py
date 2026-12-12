#!/usr/bin/env python3
"""T07 enhanced E-LS queue runner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from radar_t03.aggregate import checkpoint_rounds
from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t06_search import (
    ParallelLocalSearch,
    run_e1_to_ls_batch,
    run_els_batch,
    time_els_variant,
)
from radar_t03.t07 import BASE_CONFIGS, gap, select_base
from radar_t03.t07_search import run_els_pool_batch, run_els_rew_batch


VARIANTS = ("A-pool", "A-rew", "A-ils4", "A-ils16")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_progress(run_dir: Path, line: str) -> None:
    path = run_dir / "RESULT.md"
    with path.open("a") as handle:
        handle.write(f"- {line}\n")


def base_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "t07_state.json"
    if path.exists():
        state = json.loads(path.read_text())
    else:
        selection = select_base(run_dir.parent / "t06_20261207")
        state = {"base_selection": selection, "base": selection["selected"]}
        write_json(path, state)
    selected = state["base"]
    if selected not in BASE_CONFIGS:
        raise RuntimeError(f"unsupported selected base: {selected}")
    state["config"] = BASE_CONFIGS[selected]
    return state


def save_batch(path: Path, *, trajectory: np.ndarray, routes: np.ndarray, indices: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trajectory = np.asarray(trajectory, dtype=np.float32)
    routes = np.asarray(routes)
    indices = np.asarray(indices, dtype=np.int32)
    expected = len(indices)
    if trajectory.ndim != 2:
        raise ValueError(f"{path}: trajectory must be two-dimensional, got {trajectory.shape}")
    if trajectory.shape[0] != expected and trajectory.shape[1] == expected:
        trajectory = trajectory.T
    if trajectory.shape[0] != expected:
        raise ValueError(
            f"{path}: trajectory has {trajectory.shape[0]} rows, expected {expected}"
        )
    if routes.ndim != 2 or routes.shape[0] != expected:
        raise ValueError(f"{path}: routes shape {routes.shape} does not match {expected} instances")
    costs = trajectory[:, -1]
    if not np.isfinite(costs).all():
        raise FloatingPointError(f"{path}: costs contain NaN or infinity")
    width = routes.shape[1]
    np.savez_compressed(
        path,
        trajectory=trajectory,
        costs=costs.astype(np.float32),
        routes=routes.astype(np.int32).reshape(expected, width),
        instance_indices=indices,
    )


def load_existing_batch(path: Path, *, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        with np.load(path) as payload:
            trajectory = np.asarray(payload["trajectory"], dtype=np.float32)
            routes = np.asarray(payload["routes"], dtype=np.int64)
            saved_indices = np.asarray(payload["instance_indices"], dtype=np.int32)
            costs = np.asarray(payload["costs"], dtype=np.float32)
    except (KeyError, OSError, ValueError):
        return None
    if trajectory.ndim != 2 or trajectory.shape[0] != len(indices):
        return None
    if routes.ndim != 2 or routes.shape[0] != len(indices):
        return None
    if saved_indices.shape != indices.shape or not np.array_equal(saved_indices, indices):
        return None
    if costs.shape != (len(indices),) or not np.isfinite(costs).all():
        return None
    return trajectory, routes


def load_existing_control(path: Path, *, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        with np.load(path) as payload:
            costs = np.asarray(payload["costs"], dtype=np.float32)
            routes = np.asarray(payload["routes"], dtype=np.int64)
            saved_indices = np.asarray(payload["instance_indices"], dtype=np.int32)
    except (KeyError, OSError, ValueError):
        return None
    if costs.shape != (len(indices),) or not np.isfinite(costs).all():
        return None
    if routes.ndim != 2 or routes.shape[0] != len(indices):
        return None
    if saved_indices.shape != indices.shape or not np.array_equal(saved_indices, indices):
        return None
    return costs, routes


def run_variant(
    *,
    variant: str,
    problem: str,
    runtime: Any,
    round_count: int,
    batches: list[tuple[int, Any]],
    workers: int,
    seed: int,
    base: dict[str, Any],
    run_dir: Path,
    resume: bool = True,
    start: int = 0,
    batch_size: int = 128,
    output_subdir: str = "round1",
    w_variant: str = "A-ils16",
) -> dict[str, Any]:
    trajectories = []
    final_routes = None
    for batch_index, batch in batches:
        batch_start = start + batch_index * batch_size
        indices = np.arange(
            batch_start,
            batch_start + int(batch.batch_size[0]),
            dtype=np.int32,
        )
        output_path = run_dir / output_subdir / problem / variant / f"batch_{batch_index:03d}.npz"
        existing = load_existing_batch(output_path, indices=indices) if resume else None
        if existing is not None:
            trajectory, routes = existing
            trajectories.append(trajectory)
            final_routes = routes
            continue
        tds = [
            runtime.td[index].cpu() for index in range(batch_start, batch_start + int(batch.batch_size[0]))
        ]
        ls = ParallelLocalSearch(
            problem=problem,
            tds=tds,
            workers=workers,
            seed=seed + batch_start,
        )
        try:
            seed_everything(seed + batch_start)
            if variant == "A-pool":
                result = run_els_pool_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=round_count,
                    ls=ls,
                    base_lambda=float(base.get("eas_lambda") or 0.013),
                    base_k=int(base.get("k", 1)),
                )
            elif variant == "A-rew":
                result = run_els_rew_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=round_count,
                    ls=ls,
                    base_lambda=float(base.get("eas_lambda") or 0.013),
                )
            elif variant == "E1-LS":
                result = run_e1_to_ls_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=round_count,
                    ls=ls,
                )
            elif variant in {"B", "W"}:
                ils_iterations = (
                    16
                    if variant == "W" and w_variant == "A-ils16"
                    else 4
                    if variant == "W" and w_variant == "A-ils4"
                    else 0
                )
                result = run_els_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=round_count,
                    ls=ls,
                    eas_lambda=base.get("eas_lambda"),
                    k=int(base.get("k", 1)),
                    teacher_from_ls=True,
                    ils_iterations=ils_iterations,
                )
            else:
                ils_iterations = 4 if variant == "A-ils4" else 16
                result = run_els_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=round_count,
                    ls=ls,
                    eas_lambda=base.get("eas_lambda"),
                    k=int(base.get("k", 1)),
                    ils_iterations=ils_iterations,
                )
        finally:
            ls.close()
        save_batch(
            output_path,
            trajectory=result["trajectory"],
            routes=result["routes"],
            indices=indices,
        )
        trajectories.append(result["trajectory"])
        final_routes = result["routes"]
    return {"rounds": round_count, "trajectory": np.concatenate(trajectories), "routes": final_routes}


def run_round1(
    *,
    data_root: Path,
    t06_run: Path,
    run_dir: Path,
    device_index: int,
    workers: int,
    seed: int,
    variants: tuple[str, ...] = VARIANTS,
) -> dict[str, Any]:
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown variants: {sorted(unknown)}")
    state = base_config(t06_run)
    base = state["config"]
    write_json(run_dir / "t07_state.json", state)
    base_timing = json.loads((t06_run / "t06_timing.json").read_text())
    references = json.loads((t06_run / "t06_references.json").read_text())["problems"]
    output_path = run_dir / "t07_round1.json"
    if output_path.exists():
        output = json.loads(output_path.read_text())
    else:
        output = {"base": state, "variants": {}, "not_run": []}
    output["base"] = state
    output["not_run"] = [item for item in output.get("not_run", []) if item.get("group") != "A-pool"]
    for problem in ("rcvrp", "rcvrptw"):
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=128,
            device=torch.device(f"cuda:{device_index}"),
        )
        batches = []
        for batch_index, batch in enumerate(runtime.loader):
            if batch_index >= 2:
                break
            batches.append((batch_index, batch))
        first_index, first_batch = batches[0]
        first_start = first_index * 128
        first_tds = [
            runtime.td[index].cpu()
            for index in range(first_start, first_start + int(first_batch.batch_size[0]))
        ]
        first_ls = ParallelLocalSearch(
            problem=problem,
            tds=first_tds,
            workers=workers,
            seed=seed,
        )
        try:
            for variant in variants:
                ils_iterations = 4 if variant == "A-ils4" else 16 if variant == "A-ils16" else 0
                if variant in {"A-pool", "A-rew"}:
                    continue
                measured = time_els_variant(
                    problem=problem,
                    runtime=runtime,
                    batch=first_batch,
                    ls=first_ls,
                    repeats=20,
                    eas_lambda=base.get("eas_lambda"),
                    k=int(base.get("k", 1)),
                    teacher_from_ls=True,
                    ils_iterations=ils_iterations,
                )
                output.setdefault("timing", {}).setdefault(problem, {})[variant] = measured
                write_json(run_dir / "t07_timing.json", output.get("timing", {}))
        finally:
            first_ls.close()

        problem_output = {}
        reference = float(references[problem]["mean_cost"])
        base_cost = float(base_timing[problem]["e_ls_median_seconds"])
        for variant in variants:
            if variant in output.get("timing", {}).get(problem, {}):
                measured = output["timing"][problem][variant]["median_seconds"]
            else:
                ls = ParallelLocalSearch(
                    problem=problem,
                    tds=first_tds,
                    workers=workers,
                    seed=seed,
                )
                try:
                    started = time.perf_counter()
                    run_variant(
                        variant=variant,
                        problem=problem,
                        runtime=runtime,
                        round_count=2,
                        batches=batches[:1],
                        workers=workers,
                        seed=seed,
                        base=base,
                        run_dir=run_dir / "timing_tmp",
                        resume=False,
                    )
                    measured = (time.perf_counter() - started) / 2
                finally:
                    ls.close()
                output.setdefault("timing", {}).setdefault(problem, {})[variant] = {
                    "median_seconds": measured,
                    "raw_seconds": [],
                }
                write_json(run_dir / "t07_timing.json", output["timing"])
            base_rounds = int(base_timing[problem]["e_ls_rounds"])
            rounds = base_rounds
            if measured > 1.10 * base_cost:
                rounds = max(1, int(base_rounds * base_cost / measured))
            result = run_variant(
                variant=variant,
                problem=problem,
                runtime=runtime,
                round_count=rounds,
                batches=batches,
                workers=workers,
                seed=seed,
                base=base,
                run_dir=run_dir,
            )
            checkpoints = {}
            for fraction, round_count in checkpoint_rounds(rounds).items():
                mean_cost = float(result["trajectory"][:, round_count - 1].mean())
                checkpoints[fraction] = {
                    "round": round_count,
                    "mean_cost": mean_cost,
                    "gap_percent": gap(mean_cost, reference),
                }
            problem_output[variant] = {
                "rounds": rounds,
                "timing": output["timing"][problem][variant],
                "checkpoints": checkpoints,
            }
            output["variants"].setdefault(problem, {})[variant] = problem_output[variant]
            write_json(output_path, output)
            append_progress(run_dir, f"{problem} {variant} completed")
        del runtime
        torch.cuda.empty_cache()
    return output


def run_ils_control(
    *,
    data_root: Path,
    t06_run: Path,
    run_dir: Path,
    problem: str,
    iterations_factor: int,
    target_rounds: int,
    workers: int,
    seed: int,
) -> dict[str, Any]:
    runtime = load_runtime(
        problem_specs(data_root)[problem],
        batch_size=128,
        device=torch.device("cpu"),
    )
    costs = []
    routes_out = []
    for batch_index, batch in enumerate(runtime.loader):
        if batch_index >= 2:
            break
        batch_start = batch_index * 128
        indices = np.arange(
            batch_start,
            batch_start + int(batch.batch_size[0]),
            dtype=np.int32,
        )
        output_path = (
            run_dir / "controls" / problem / f"E1_ILS_{iterations_factor}" / f"batch_{batch_index:03d}.npz"
        )
        existing = load_existing_control(output_path, indices=indices)
        if existing is not None:
            existing_costs, existing_routes = existing
            costs.append(existing_costs)
            routes_out.append(existing_routes)
            continue
        tds = [
            runtime.td[index].cpu() for index in range(batch_start, batch_start + int(batch.batch_size[0]))
        ]
        t06_path = t06_run / "gpu" / problem / "E1_LS" / f"batch_{batch_index:03d}.npz"
        with np.load(t06_path) as payload:
            actions = payload["routes"]
        ls = ParallelLocalSearch(
            problem=problem,
            tds=tds,
            workers=workers,
            seed=seed + batch_start,
        )
        try:
            result = ls.ils(
                actions,
                iterations=iterations_factor * target_rounds,
                seed=seed,
            )
        finally:
            ls.close()
        costs.append(result.costs)
        routes_out.append(result.actions)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            costs=result.costs.astype(np.float32),
            routes=result.actions.astype(np.int32),
            instance_indices=indices,
        )
        append_progress(run_dir, f"{problem} E1-ILS-{iterations_factor} batch {batch_index + 1} completed")
    return {
        "problem": problem,
        "iterations_factor": iterations_factor,
        "target_rounds": target_rounds,
        "mean_cost": float(np.concatenate(costs).mean()),
    }


def run_confirmation(
    *,
    data_root: Path,
    t06_run: Path,
    run_dir: Path,
    device_index: int,
    workers: int,
    seed: int,
    group: str,
    start: int = 256,
    count: int = 256,
) -> dict[str, Any]:
    from radar_t03.t05 import make_subset_loader

    state = base_config(run_dir)
    base = state["config"]
    timing = json.loads((t06_run / "t06_timing.json").read_text())
    supplement = json.loads((t06_run / "t06_supplement_gpu.json").read_text())
    round1 = json.loads((run_dir / "t07_round1.json").read_text())
    final = json.loads((run_dir / "t07_round1_final.json").read_text())
    references = json.loads((t06_run / "confirm_references.json").read_text())["problems"]
    result: dict[str, Any] = {"group": group, "start": start, "instances": count, "problems": {}}
    for problem in ("rcvrp", "rcvrptw"):
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=128,
            device=torch.device(f"cuda:{device_index}"),
        )
        loader = make_subset_loader(runtime.td, start=start, count=count, batch_size=128)
        batches = list(enumerate(loader))
        if group == "B":
            rounds = int(supplement["problems"][problem]["E_LS_k8"]["rounds"])
        elif group == "E1-LS":
            rounds = int(timing[problem]["e1_rounds"])
        elif group == "W":
            selected = final["round1"]["W_candidate"]
            if selected not in {"B", "A-ils4", "A-ils16"}:
                raise RuntimeError(f"unsupported confirmation W: {selected}")
            rounds = (
                int(supplement["problems"][problem]["E_LS_k8"]["rounds"])
                if selected == "B"
                else int(round1["variants"][problem][selected]["rounds"])
            )
        else:
            raise ValueError(f"unsupported confirmation group: {group}")
        variant_result = run_variant(
            variant=group,
            problem=problem,
            runtime=runtime,
            round_count=rounds,
            batches=batches,
            workers=workers,
            seed=seed,
            base=base,
            run_dir=run_dir,
            start=start,
            output_subdir="confirmation",
            resume=True,
            w_variant=final["round1"]["W_candidate"],
        )
        checkpoints = {}
        for fraction, round_index in checkpoint_rounds(rounds).items():
            values = variant_result["trajectory"][:, round_index - 1]
            mean = float(values.mean())
            checkpoints[fraction] = {
                "round": round_index,
                "mean_cost": mean,
                "gap_percent": gap(mean, float(references[problem]["mean_cost"])),
            }
        result["problems"][problem] = {
            "rounds": rounds,
            "checkpoints": checkpoints,
            "routes_batches": len(batches),
        }
        write_json(run_dir / f"t07_confirmation_{group}.json", result)
        append_progress(run_dir, f"confirmation {group} {problem} completed")
        del runtime
        torch.cuda.empty_cache()
    return result


def run_atsp_w(
    *,
    data_root: Path,
    t06_run: Path,
    run_dir: Path,
    device_index: int,
    workers: int,
    seed: int,
) -> dict[str, Any]:
    runtime = load_runtime(
        problem_specs(data_root)["atsp"],
        batch_size=128,
        device=torch.device(f"cuda:{device_index}"),
    )
    batches = list(enumerate(runtime.loader))
    batches = batches[:2]
    state = base_config(run_dir)
    result = run_variant(
        variant="W",
        problem="atsp",
        runtime=runtime,
        round_count=98,
        batches=batches,
        workers=workers,
        seed=seed,
        base=state["config"],
        run_dir=run_dir,
        output_subdir="confirmation",
        resume=True,
        start=0,
        w_variant="A-ils16",
    )
    reference = float(
        json.loads((t06_run / "t06_references.json").read_text())[
            "problems"
        ]["atsp"]["mean_cost"]
    )
    checkpoints = {}
    for fraction, round_index in checkpoint_rounds(98).items():
        mean = float(result["trajectory"][:, round_index - 1].mean())
        checkpoints[fraction] = {
            "round": round_index,
            "mean_cost": mean,
            "gap_percent": gap(mean, reference),
        }
    payload = {
        "group": "W",
        "problem": "atsp",
        "rounds": 98,
        "reference_mean_cost": reference,
        "checkpoints": checkpoints,
    }
    write_json(run_dir / "t07_confirmation_atsp_W.json", payload)
    append_progress(run_dir, "confirmation W atsp completed")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "round1",
            "ils-control",
            "controls-all",
            "confirmation",
            "atsp-w",
        ),
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--t06-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="comma-separated round-one variants",
    )
    parser.add_argument("--problem", choices=("rcvrp", "rcvrptw"), default="rcvrp")
    parser.add_argument("--iterations-factor", type=int, choices=(4, 16), default=4)
    parser.add_argument("--target-rounds", type=int, default=1)
    parser.add_argument("--group", choices=("B", "W", "E1-LS"), default="B")
    parser.add_argument("--start", type=int, default=256)
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    if args.command == "prepare":
        payload = base_config(args.t06_run)
        write_json(args.run_dir / "t07_state.json", payload)
    elif args.command == "round1":
        payload = run_round1(
            data_root=args.data_root,
            t06_run=args.t06_run,
            run_dir=args.run_dir,
            device_index=args.device_index,
            workers=args.workers,
            seed=args.seed,
            variants=tuple(item.strip() for item in args.variants.split(",") if item.strip()),
        )
    elif args.command == "ils-control":
        payload = run_ils_control(
            data_root=args.data_root,
            t06_run=args.t06_run,
            run_dir=args.run_dir,
            problem=args.problem,
            iterations_factor=args.iterations_factor,
            target_rounds=args.target_rounds,
            workers=args.workers,
            seed=args.seed,
        )
    elif args.command == "controls-all":
        round1 = json.loads((args.run_dir / "t07_round1.json").read_text())
        payload = {"controls": {}}
        for problem in ("rcvrp", "rcvrptw"):
            for factor in (4, 16):
                target_rounds = int(
                    round1["variants"][problem][f"A-ils{factor}"]["rounds"]
                )
                result = run_ils_control(
                    data_root=args.data_root,
                    t06_run=args.t06_run,
                    run_dir=args.run_dir,
                    problem=problem,
                    iterations_factor=factor,
                    target_rounds=target_rounds,
                    workers=args.workers,
                    seed=args.seed,
                )
                payload["controls"].setdefault(problem, {})[f"E1_ILS_{factor}"] = result
                write_json(args.run_dir / "t07_ils_controls.json", payload)
    elif args.command == "atsp-w":
        payload = run_atsp_w(
            data_root=args.data_root,
            t06_run=args.t06_run,
            run_dir=args.run_dir,
            device_index=args.device_index,
            workers=args.workers,
            seed=args.seed,
        )
    else:
        payload = run_confirmation(
            data_root=args.data_root,
            t06_run=args.t06_run,
            run_dir=args.run_dir,
            device_index=args.device_index,
            workers=args.workers,
            seed=args.seed,
            group=args.group,
            start=args.start,
            count=args.count,
        )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
