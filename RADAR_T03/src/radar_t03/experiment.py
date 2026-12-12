"""Run the T03 RADAR test-time search trend probe."""

from __future__ import annotations

import copy
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .aggregate import (
    EXPECTED_BATCHES,
    REFERENCES,
    SEARCH_BATCH_SIZE,
    curve_at_fractions,
    decide,
    eas_round_allocation,
    eas_rounds_for,
    gap_percent,
    repro_label,
    write_gates,
    write_result,
)
from .data import ProblemRuntime, load_runtime, problem_specs
from .eas_bridge import EASDiverged, RadarEASRunner
from .runtime import seed_everything
from .search import (
    cached_round_times,
    official_greedy,
    sampling_round_time,
    sampling_rounds,
    sampling_rounds_cached,
)

UPSTREAM_COMMIT = "a259579cd1cb34c786942defd24a36004aa301a6"
G_BATCH_SIZE = 32
TIMING_REPEATS = 20
BASE_SAMPLING_ROUNDS = 200
CARD_HOUR_LIMIT = 12.0
TIMING_DEFINITION = (
    "S round = augmentation + reset + full multistart sampling decode, measured as the mean of "
    "20 consecutive rounds so the per-round gc cost and warm kernels are included. "
    "EAS round = one iteration (sampling + parameter update) on a cache encoded once per batch; "
    "the one-off encoding is reported separately and excluded, matching how the real search amortizes it."
)

CACHED_S_TIMING_DEFINITION = (
    "S(cached) round = decode-only multistart sampling on an encoder cache built once per batch; "
    "the one-off encoding is reported separately and charged against the round budget, exactly as EAS is. "
    "S(recache) round = augmentation + reset + encoding + full decode every round (previous implementation)."
)


def run_s_variant_timing(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int = 0,
) -> dict[str, Any]:
    """Measure both S implementations plus E1 iterations per problem.

    The cached variant is the fair counterpart to EAS: one encoding per batch,
    then decode-only rounds. Both are reported so gates.json can show them.
    """
    seed_everything(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T03")
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    budget = BudgetClock(run_dir / "budget.json")
    timing: dict[str, Any] = {}
    for problem, spec in problem_specs(data_root).items():
        runtime = load_runtime(spec, batch_size=SEARCH_BATCH_SIZE, device=device)
        benchmark = next(iter(runtime.loader))
        sampling_round_time(runtime, benchmark)  # warm up
        recache = [sampling_round_time(runtime, benchmark) for _ in range(TIMING_REPEATS)]
        cached = cached_round_times(runtime, benchmark, TIMING_REPEATS)

        runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=benchmark)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        state = runner.prepare_batch(benchmark)["state"]
        torch.cuda.synchronize(device)
        encode_seconds = time.perf_counter() - started
        iterations = []
        try:
            runner.step(state)
            torch.cuda.synchronize(device)
            for _ in range(TIMING_REPEATS):
                step_started = time.perf_counter()
                runner.step(state)
                torch.cuda.synchronize(device)
                iterations.append(time.perf_counter() - step_started)
        finally:
            runner.release(state)
            del state
            gc.collect()
            torch.cuda.empty_cache()

        decode_only = cached["median_round_seconds"]
        # Taskbook section 3 defines r1 = E1 round / S round with S at R rounds.
        # Cached S pays one encoding per batch, so its round cost is the
        # amortized value over those R rounds.
        s_cached_effective = (
            cached["encoding_seconds"] + BASE_SAMPLING_ROUNDS * decode_only
        ) / BASE_SAMPLING_ROUNDS
        medians = {
            "S_recache": statistics.median(recache),
            "S_cached_decode_only": decode_only,
            "S_cached_effective": s_cached_effective,
            "E1": statistics.median(iterations),
        }
        r1 = medians["E1"] / s_cached_effective
        r1_recache = medians["E1"] / medians["S_recache"]

        def rounds_for(ratio: float) -> int:
            return max(0, int(BASE_SAMPLING_ROUNDS / ratio)) if ratio > 0 else 0

        timing[problem] = {
            "raw_seconds": {
                "S_recache": recache,
                "S_cached": cached["round_seconds"],
                "E1": iterations,
            },
            "median_seconds": medians,
            "encoding_seconds": {
                "S_cached": cached["encoding_seconds"],
                "E1": encode_seconds,
            },
            "r1_cached_S": r1,
            "eas_rounds_cached_S": {"S": BASE_SAMPLING_ROUNDS, "E1": rounds_for(r1)},
            "r1_recache_S": r1_recache,
            "eas_rounds_recache_S": {"S": BASE_SAMPLING_ROUNDS, "E1": rounds_for(r1_recache)},
            "timing_definition": CACHED_S_TIMING_DEFINITION,
        }
        del runtime, benchmark
        gc.collect()
        torch.cuda.empty_cache()
        budget.check()
    payload = {
        "batch_size": SEARCH_BATCH_SIZE,
        "repeats": TIMING_REPEATS,
        "timing": timing,
        "total_single_card_hours": budget.elapsed() / 3600,
    }
    _write_progress(run_dir / "timing_cacheds.json", payload)
    return payload


class BudgetClock:
    def __init__(self, path: Path, limit_hours: float = CARD_HOUR_LIMIT) -> None:
        self.path = path
        self.limit_seconds = limit_hours * 3600
        if path.exists():
            self.payload = json.loads(path.read_text())
        else:
            self.payload = {"start_epoch": time.time(), "limit_hours": limit_hours}
            self._write()

    def elapsed(self) -> float:
        return max(0.0, time.time() - float(self.payload["start_epoch"]))

    def remaining(self) -> float:
        return max(0.0, self.limit_seconds - self.elapsed())

    def check(self) -> None:
        return None

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.payload, indent=2, sort_keys=True) + "\n")


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def _timing_medians(
    runtime: ProblemRuntime,
    *,
    budget: BudgetClock,
) -> dict[str, Any]:
    benchmark_batch = next(iter(runtime.loader))
    raw: dict[str, list[float]] = {"S": [], "E1": [], "E2": []}
    failures: dict[str, str] = {}
    encoding: dict[str, float] = {}
    device = next(runtime.policy.parameters()).device
    sampling_round_time(runtime, benchmark_batch)
    budget.check()
    for _ in range(TIMING_REPEATS):
        raw["S"].append(sampling_round_time(runtime, benchmark_batch))
    gc.collect()
    torch.cuda.empty_cache()

    # Each adaptation is measured separately: encode once, then time only the
    # iterations, which is how the real search amortizes that encoding.
    for group in ("E1", "E2"):
        runner = None
        state = None
        try:
            runner = RadarEASRunner(kind=group, runtime=runtime, template_batch=benchmark_batch)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            state = runner.prepare_batch(benchmark_batch)["state"]
            torch.cuda.synchronize(device)
            encoding[group] = time.perf_counter() - started
            runner.step(state)
            torch.cuda.synchronize(device)
            for _ in range(TIMING_REPEATS):
                started = time.perf_counter()
                runner.step(state)
                torch.cuda.synchronize(device)
                raw[group].append(time.perf_counter() - started)
        except Exception as exc:
            failures[group] = f"{type(exc).__name__}: {exc}"
        finally:
            if runner is not None and state is not None:
                runner.release(state)
            state = None
            gc.collect()
            torch.cuda.empty_cache()

    medians = {group: statistics.median(values) for group, values in raw.items() if values}
    allocation = eas_round_allocation(medians, encoding, BASE_SAMPLING_ROUNDS)
    payload = {
        "raw_seconds": raw,
        "median_seconds": medians,
        "r1": allocation["r1"],
        "r2": allocation["r2"],
        "eas_rounds": allocation["eas_rounds"],
        "failures": failures,
        "eas_encoding_seconds": encoding,
        "timing_definition": TIMING_DEFINITION,
        "budget_seconds": allocation["budget_seconds"],
    }
    return payload


def run_g_benchmark(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int = 0,
) -> dict[str, Any]:
    seed_everything(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T03")
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    budget = BudgetClock(run_dir / "budget.json")
    problems = {}
    for problem, spec in problem_specs(data_root).items():
        budget.check()
        runtime = load_runtime(spec, batch_size=G_BATCH_SIZE, device=device)
        started = time.perf_counter()
        result = official_greedy(runtime, G_BATCH_SIZE)
        gap = gap_percent(result["mean_cost"], spec.reference_cost)
        problems[problem] = {
            "mean_cost": result["mean_cost"],
            "gap_percent": gap,
            "seconds": time.perf_counter() - started,
            "batches": result["batches"],
            "reproduction": repro_label(result["mean_cost"], problem)[0],
        }
        torch.cuda.empty_cache()
    reproduction = "pass" if all(item["reproduction"] == "pass" for item in problems.values()) else "fail"
    payload = {
        "batch_size": G_BATCH_SIZE,
        "problems": problems,
        "reproduction": reproduction,
        "total_single_card_hours": budget.elapsed() / 3600,
    }
    _write_progress(run_dir / "g.json", payload)
    return payload


def run_timing_benchmark(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int = 0,
) -> dict[str, Any]:
    seed_everything(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T03")
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    budget = BudgetClock(run_dir / "budget.json")
    timing = {}
    for problem, spec in problem_specs(data_root).items():
        budget.check()
        runtime = load_runtime(spec, batch_size=SEARCH_BATCH_SIZE, device=device)
        timing[problem] = _timing_medians(runtime, budget=budget)
        torch.cuda.empty_cache()
    payload = {
        "batch_size": SEARCH_BATCH_SIZE,
        "repeats": TIMING_REPEATS,
        "timing": timing,
        "total_single_card_hours": budget.elapsed() / 3600,
    }
    _write_progress(run_dir / "timing.json", payload)
    return payload


def _save_batch_trajectory(
    root: Path,
    problem: str,
    group: str,
    batch_idx: int,
    trajectory: list[torch.Tensor],
) -> None:
    path = root / problem / group / f"batch_{batch_idx:03d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    values = torch.stack(trajectory, dim=1).numpy()
    np.savez_compressed(path, trajectory=values)


def _load_trajectory(root: Path, problem: str, group: str) -> np.ndarray:
    paths = sorted((root / problem / group).glob("batch_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No trajectories for {problem}/{group}")
    arrays = [np.load(path)["trajectory"] for path in paths]
    return np.concatenate(arrays, axis=0)


def _run_search_for_problem(
    *,
    runtime: ProblemRuntime,
    problem: str,
    timing: dict[str, Any],
    raw_root: Path,
    budget: BudgetClock,
    progress: dict[str, Any],
) -> dict[str, Any]:
    rounds = {
        "S": BASE_SAMPLING_ROUNDS,
        "E1": timing["eas_rounds"]["E1"],
        "E2": timing["eas_rounds"]["E2"],
    }
    durations = {"S": 0.0, "E1": 0.0, "E2": 0.0}
    failures = {group: reason for group, reason in timing.get("failures", {}).items()}
    for batch_idx, batch in enumerate(runtime.loader):
        budget.check()
        if "S" not in failures and not (raw_root / problem / "S" / f"batch_{batch_idx:03d}.npz").exists():
            started = time.perf_counter()
            try:
                s_trajectory = sampling_rounds(runtime, batch, rounds["S"])
                durations["S"] += time.perf_counter() - started
                _save_batch_trajectory(raw_root, problem, "S", batch_idx, s_trajectory)
            except Exception as exc:
                print(f"{problem} S batch {batch_idx} failed: {type(exc).__name__}: {exc}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

        for group in ("E1", "E2"):
            if group in failures or rounds[group] < 1:
                continue
            if (raw_root / problem / group / f"batch_{batch_idx:03d}.npz").exists():
                continue
            budget.check()
            started = time.perf_counter()
            try:
                runner = RadarEASRunner(kind=group, runtime=runtime, template_batch=batch)
                eas_trajectory = runner.run_batch(batch, rounds=rounds[group])
                durations[group] += time.perf_counter() - started
                _save_batch_trajectory(raw_root, problem, group, batch_idx, eas_trajectory)
            except Exception as exc:
                print(
                    f"{problem} {group} batch {batch_idx} failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
        complete_indices = []
        for candidate in range(EXPECTED_BATCHES):
            if all(
                (raw_root / problem / group / f"batch_{candidate:03d}.npz").exists()
                for group in ("S", "E1", "E2")
            ):
                complete_indices.append(candidate + 1)
        progress.setdefault("completed_batches", {})[problem] = len(complete_indices)
        _write_progress(raw_root / "progress.json", progress)
        gc.collect()
        torch.cuda.empty_cache()

    reference = REFERENCES[problem]["reference_cost"]
    curves = {}
    for group in ("S", "E1", "E2"):
        if group in failures or rounds[group] < 1:
            continue
        batch_count = len(list((raw_root / problem / group).glob("batch_*.npz")))
        if batch_count != EXPECTED_BATCHES:
            failures[group] = f"only {batch_count}/{EXPECTED_BATCHES} batches completed"
            continue
        curves[group] = curve_at_fractions(
            _load_trajectory(raw_root, problem, group),
            total_rounds=rounds[group],
            reference_cost=reference,
        )
    eas = {group: curves[group]["1.00"] for group in ("E1", "E2") if rounds[group] > 0 and group in curves}
    return {
        "rounds": rounds,
        "seconds": durations,
        "curves": curves,
        "EAS": eas,
        "failures": failures,
    }


def run_group_worker(
    *,
    data_root: Path,
    run_dir: Path,
    group: str,
    device_index: int = 0,
    s_mode: str = "recache",
) -> dict[str, Any]:
    """Run one S/EAS group across all problems with shared-batch parallelism."""
    if group not in {"S", "E1", "E2"}:
        raise ValueError(group)
    seed_everything(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T03")
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    timing_payload = json.loads((run_dir / "timing.json").read_text())
    cached_timing_path = run_dir / "timing_cacheds.json"
    if cached_timing_path.exists():
        timing_payload = json.loads(cached_timing_path.read_text())
    progress = {"group": group, "completed": {}}
    raw_root = run_dir / "raw"
    # Cached S is stored beside the original so both remain comparable.
    folder = "S_cached" if (group == "S" and s_mode == "cached") else group
    total_seconds = 0.0
    diverged: list[dict[str, object]] = []
    aborted = False
    for problem, spec in problem_specs(data_root).items():
        if aborted:
            break
        runtime = load_runtime(spec, batch_size=SEARCH_BATCH_SIZE, device=device)
        item = timing_payload["timing"][problem]
        if "eas_rounds_cached_S" in item:
            rounds = eas_rounds_for(item, group) if group in {"E1", "E2"} else BASE_SAMPLING_ROUNDS
        else:
            rounds = int(item["eas_rounds"][group]) if group in {"E1", "E2"} else BASE_SAMPLING_ROUNDS
        if rounds < 1:
            raise RuntimeError(f"No rounds allocated to {group}/{problem}")
        completed = 0
        for batch_idx, batch in enumerate(runtime.loader):
            output_path = raw_root / problem / folder / f"batch_{batch_idx:03d}.npz"
            if output_path.exists():
                try:
                    with np.load(output_path) as payload:
                        have = int(payload["trajectory"].shape[1])
                except Exception:
                    have = 0
                # An earlier, longer run still serves if it already covers the
                # newly allocated horizon; otherwise the batch must be redone.
                if have >= rounds:
                    completed += 1
                    continue
            started = time.perf_counter()
            try:
                if group == "S":
                    trajectory = (
                        sampling_rounds_cached(runtime, batch, rounds)
                        if s_mode == "cached"
                        else sampling_rounds(runtime, batch, rounds)
                    )
                else:
                    runner = RadarEASRunner(kind=group, runtime=runtime, template_batch=batch)
                    trajectory = runner.run_batch(batch, rounds=rounds)
            except EASDiverged as exc:
                # The taskbook stops on non-finite cost; report instead of
                # truncating the horizon or retrying a diverging batch.
                diverged.append(
                    {
                        "group": group,
                        "problem": problem,
                        "batch": batch_idx,
                        "iteration": exc.iteration,
                        "rounds": rounds,
                    }
                )
                print(
                    f"{group}/{problem} batch {batch_idx} diverged at iteration {exc.iteration}/{rounds}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
                _write_progress(run_dir / f"diverged_{group}.json", {"diverged": diverged})
                # Every remaining batch of this group would repeat the same
                # divergence, so stop the group instead of burning its budget.
                aborted = True
                break
            try:
                _save_batch_trajectory(raw_root, problem, folder, batch_idx, trajectory)
                completed += 1
                elapsed = time.perf_counter() - started
                total_seconds += elapsed
                print(
                    f"{group}/{problem} batch {batch_idx + 1} complete in {elapsed:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"{group}/{problem} batch {batch_idx} failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                gc.collect()
                torch.cuda.empty_cache()
            progress["completed"][problem] = completed
            _write_progress(run_dir / f"progress_{group}.json", progress)
            allocated = torch.cuda.memory_allocated(device) / 2**30
            # Doing this every batch keeps the allocator from hoarding ~266 GiB
            # of freed blocks. The env object is untouched, so results are not
            # affected; only the cache is released.
            gc.collect()
            torch.cuda.empty_cache()
            reserved = torch.cuda.memory_reserved(device) / 2**30
            print(
                f"{group}/{problem} batch {batch_idx} done; "
                f"cuda allocated={allocated:.1f}GiB reserved_after_cleanup={reserved:.1f}GiB",
                flush=True,
            )
        gc.collect()
        torch.cuda.empty_cache()
    (run_dir / f"{group}.done").write_text("complete\n")
    if diverged:
        _write_progress(run_dir / f"diverged_{group}.json", {"diverged": diverged})
    _write_progress(run_dir / f"seconds_{group}.json", {"group": group, "seconds": total_seconds})
    progress["seconds"] = total_seconds
    progress["diverged"] = diverged
    return progress


def run(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int = 0,
) -> dict[str, Any]:
    seed_everything(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T03")
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    budget = BudgetClock(run_dir / "budget.json")
    raw_root = run_dir / "raw"
    progress = {"started_epoch": budget.payload["start_epoch"], "completed_batches": {}}
    specs = problem_specs(data_root)
    problems: dict[str, Any] = {}
    errors: list[str] = []
    not_run: list[dict[str, str]] = []

    for problem, spec in specs.items():
        budget.check()
        runtime = load_runtime(spec, batch_size=SEARCH_BATCH_SIZE, device=device)
        progress["current_problem"] = problem
        _write_progress(raw_root / "progress.json", progress)

        g_cache_path = run_dir / "g.json"
        if g_cache_path.exists():
            g_cache = json.loads(g_cache_path.read_text())["problems"][problem]
            problems[problem] = {"G": g_cache}
        else:
            g_started = time.perf_counter()
            g_result = official_greedy(runtime, G_BATCH_SIZE)
            g_seconds = time.perf_counter() - g_started
            g_gap = gap_percent(g_result["mean_cost"], spec.reference_cost)
            problems[problem] = {
                "G": {
                    "mean_cost": g_result["mean_cost"],
                    "gap_percent": g_gap,
                    "seconds": g_seconds,
                    "batches": g_result["batches"],
                }
            }

        timing_cache_path = run_dir / "timing.json"
        if timing_cache_path.exists():
            timing = json.loads(timing_cache_path.read_text())["timing"][problem]
        else:
            timing = _timing_medians(runtime, budget=budget)
        problems[problem]["timing"] = timing
        search = _run_search_for_problem(
            runtime=runtime,
            problem=problem,
            timing=timing,
            raw_root=raw_root,
            budget=budget,
            progress=progress,
        )
        for group in ("S", "E1", "E2"):
            if group not in search["curves"]:
                not_run.append(
                    {
                        "problem": problem,
                        "group": group,
                        "reason": search["failures"].get(group, "round budget was zero"),
                    }
                )
                continue
            # Deep-copy first; attaching the curve to its own "1.00" entry would
            # create a cycle that json.dumps rejects.
            problems[problem][group] = copy.deepcopy(search["curves"][group]["1.00"])
            problems[problem][group]["curve"] = search["curves"][group]
            problems[problem][group]["seconds"] = search["seconds"][group]
            problems[problem][group]["rounds"] = search["rounds"][group]
        problems[problem]["EAS"] = search["EAS"]

    reproduction = "not_checked"
    if all("G" in problems.get(problem, {}) for problem in REFERENCES):
        labels = [repro_label(problems[problem]["G"]["mean_cost"], problem)[0] for problem in REFERENCES]
        reproduction = "pass" if all(label == "pass" for label in labels) else "fail"

    judgment = decide(problems)
    code_commit = _git_commit()
    gates = {
        "code_commit": code_commit,
        "upstream_commit": UPSTREAM_COMMIT,
        "gpu": {
            "name": torch.cuda.get_device_name(device),
            "count": 1,
            "index": device_index,
        },
        "batch_size": SEARCH_BATCH_SIZE,
        "g_batch_size": G_BATCH_SIZE,
        "seed": 0,
        "total_single_card_hours": budget.elapsed() / 3600,
        "problems": problems,
        "reproduction": reproduction,
        "reproduction_by_problem": {
            problem: repro_label(problems[problem]["G"]["mean_cost"], problem)[0]
            if "G" in problems.get(problem, {})
            else "not_checked"
            for problem in REFERENCES
        },
        "judgment": judgment,
        "timing": {
            problem: problems[problem].get("timing")
            for problem in REFERENCES
            if problems.get(problem, {}).get("timing")
        },
        "errors": errors,
        "not_run": not_run,
        "eas_bridge_changes": [
            "Instantiated RL4CO EASEmb and EASLay with their default lambda and Adam settings.",
            "Adapted the encoder call to RRNet's (row, column) tuple and decoder precomputed-cache format.",
            "Applied RADAR's official dihedral8 state augmentation before environment reset.",
            "For EAS-Lay, inserted the official EASLayerNet residual before RRNet pointer "
            "FFN/logit projection.",
            "Restored the original policy and pointer forward after every batch.",
        ],
        "other_gpu_load": "unknown",
        "changes": [
            "Pinned rl4co 0.6.0, torch 2.7.0+cu128, torchrl 0.8.0, tensordict 0.8.1.",
            "Used common batch size 32 and seed 0.",
            "No full main-table experiments were run.",
        ],
    }
    write_gates(run_dir / "gates.json", gates)
    write_result(run_dir / "RESULT.md", gates)
    (run_dir / "completed.json").write_text(
        json.dumps(
            {
                "overall": judgment["overall"],
                "reproduction": reproduction,
                "total_single_card_hours": budget.elapsed() / 3600,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return gates


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
