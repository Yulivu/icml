"""T05 evidence aggregation, reproducibility screen, and gated EAS prior test."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

T05_PROBLEMS = ("atsp", "rcvrp")
T05_ROUNDS = {"atsp": 98, "rcvrp": 554}
SCREEN_INSTANCES = 256
CONFIRM_INSTANCES = 1024
G_BATCH_SIZE = 32
E1_BATCH_SIZE = 128
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = 20261206
PRIOR_BETA = 2.0
ATSP_SCREEN_THRESHOLD = 0.20
ACVRP_SCREEN_THRESHOLD = 1.00
PRIOR_SCREEN_THRESHOLD = 3.00
PRIOR_CONFIRM_THRESHOLD = 2.00


def make_subset_loader(
    td: Any,
    *,
    start: int,
    count: int,
    batch_size: int,
) -> Any:
    from rl4co.data.dataset import TensorDictDataset
    from torch.utils.data import DataLoader

    subset = td[start : start + count].clone()
    return DataLoader(
        TensorDictDataset(subset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=TensorDictDataset.collate_fn,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _batch_seed(seed: int, absolute_start: int) -> int:
    return seed + absolute_start * 1009


def _save_costs_routes(
    path: Path,
    *,
    costs: np.ndarray,
    routes: np.ndarray,
    instance_indices: np.ndarray,
    trajectory: np.ndarray | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "costs": costs.astype(np.float32),
        "routes": routes.astype(np.int32),
        "instance_indices": instance_indices.astype(np.int32),
    }
    if trajectory is not None:
        payload["trajectory"] = trajectory.astype(np.float32)
    np.savez_compressed(path, **payload)


def collect_costs(directory: Path) -> np.ndarray:
    paths = sorted(directory.glob("batch_*.npz"))
    arrays = []
    for path in paths:
        with np.load(path) as payload:
            arrays.append(payload["costs"])
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float32)


def _run_g_subset(
    *,
    runtime: Any,
    root: Path,
    start: int,
    count: int,
    seed: int,
) -> dict[str, Any]:
    import torch

    from .bias_experiment import biased_greedy_batch
    from .runtime import seed_everything

    loader = make_subset_loader(
        runtime.td,
        start=start,
        count=count,
        batch_size=G_BATCH_SIZE,
    )
    output = root / "G"
    for batch_index, batch in enumerate(loader):
        path = output / f"batch_{batch_index:03d}.npz"
        if path.exists():
            continue
        absolute_start = start + batch_index * G_BATCH_SIZE
        seed_everything(_batch_seed(seed, absolute_start))
        distance = batch["distance_matrix"].detach().cpu().numpy()
        zeros = np.zeros_like(distance, dtype=np.float32)
        scales = distance.mean(axis=(1, 2)).astype(np.float32)
        result = biased_greedy_batch(
            runtime,
            batch,
            beta=0.0,
            reduced_cost=zeros,
            reduced_scale=scales,
        )
        indices = np.arange(
            absolute_start,
            absolute_start + int(batch.batch_size[0]),
            dtype=np.int32,
        )
        _save_costs_routes(
            path,
            costs=result["costs"].numpy(),
            routes=result["routes"].numpy(),
            instance_indices=indices,
        )
        print(
            f"T05 {runtime.spec.name} G batch={batch_index + 1}/{len(loader)} "
            f"mean={result['costs'].mean().item():.6f}",
            flush=True,
        )
        torch.cuda.empty_cache()
    costs = collect_costs(output)
    return {"batches": len(list(output.glob("batch_*.npz"))), "mean_cost": float(costs.mean())}


def _run_e1_subset(
    *,
    runtime: Any,
    root: Path,
    start: int,
    count: int,
    rounds: int,
    seed: int,
    beta: float,
) -> dict[str, Any]:
    import torch

    from .bias import decoder_logit_bias, reduced_cost_batch
    from .eas_bridge import EASDiverged, RadarEASRunner
    from .runtime import seed_everything

    loader = make_subset_loader(
        runtime.td,
        start=start,
        count=count,
        batch_size=E1_BATCH_SIZE,
    )
    output = root / "E1"
    failures = []
    for batch_index, batch in enumerate(loader):
        path = output / f"batch_{batch_index:03d}.npz"
        if path.exists():
            continue
        absolute_start = start + batch_index * E1_BATCH_SIZE
        seed_everything(_batch_seed(seed, absolute_start))
        reduced = None
        scales = None
        if beta > 0:
            distance = batch["distance_matrix"].detach().cpu().numpy()
            reduced, _, _ = reduced_cost_batch(distance)
            scales = distance.mean(axis=(1, 2)).astype(np.float32)
        runner = RadarEASRunner(
            kind="E1",
            runtime=runtime,
            template_batch=batch,
            reduced_cost=reduced,
            reduced_scale=scales,
        )
        try:
            with decoder_logit_bias(runtime.policy.decoder, beta):
                result = runner.run_batch_details(batch, rounds)
        except EASDiverged as exc:
            failures.append(
                {
                    "batch": batch_index,
                    "iteration": exc.iteration,
                    "rounds": rounds,
                }
            )
            print(
                f"T05 {runtime.spec.name} E1 beta={beta:g} diverged at {exc.iteration}/{rounds}",
                flush=True,
            )
            break
        trajectory = torch.stack(result["trajectory"], dim=1).numpy()
        indices = np.arange(
            absolute_start,
            absolute_start + int(batch.batch_size[0]),
            dtype=np.int32,
        )
        _save_costs_routes(
            path,
            costs=trajectory[:, -1],
            routes=result["routes"].numpy(),
            instance_indices=indices,
            trajectory=trajectory,
        )
        print(
            f"T05 {runtime.spec.name} E1 beta={beta:g} "
            f"batch={batch_index + 1}/{len(loader)} "
            f"mean={trajectory[:, -1].mean():.6f}",
            flush=True,
        )
        torch.cuda.empty_cache()
    costs = collect_costs(output)
    return {
        "batches": len(list(output.glob("batch_*.npz"))),
        "mean_cost": float(costs.mean()) if costs.size else None,
        "rounds": rounds,
        "beta": beta,
        "failures": failures,
    }


def paired_bootstrap(
    baseline: np.ndarray,
    variant: np.ndarray,
    *,
    repeats: int = BOOTSTRAP_REPEATS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if baseline.shape != variant.shape or baseline.ndim != 1:
        raise ValueError(f"paired arrays must have equal 1-D shapes: {baseline.shape}, {variant.shape}")
    if len(baseline) == 0:
        raise ValueError("paired arrays are empty")
    difference = variant - baseline
    relative = float((variant.mean() / baseline.mean() - 1.0) * 100.0)
    rng = np.random.default_rng(seed)
    bootstrap_diff = np.empty(repeats, dtype=np.float64)
    bootstrap_relative = np.empty(repeats, dtype=np.float64)
    for index in range(repeats):
        sample = rng.integers(0, len(difference), len(difference))
        base_mean = float(baseline[sample].mean())
        variant_mean = float(variant[sample].mean())
        bootstrap_diff[index] = variant_mean - base_mean
        bootstrap_relative[index] = (variant_mean / base_mean - 1.0) * 100.0
    return {
        "instances": int(len(difference)),
        "baseline_mean": float(baseline.mean()),
        "variant_mean": float(variant.mean()),
        "mean_absolute_difference": float(difference.mean()),
        "mean_relative_difference_percent": relative,
        "absolute_difference_ci95": [
            float(np.quantile(bootstrap_diff, 0.025)),
            float(np.quantile(bootstrap_diff, 0.975)),
        ],
        "relative_difference_ci95_percent": [
            float(np.quantile(bootstrap_relative, 0.025)),
            float(np.quantile(bootstrap_relative, 0.975)),
        ],
        "repeats": repeats,
        "seed": seed,
    }


def run_t05b(*, t04_ood_root: Path, output: Path) -> dict[str, Any]:
    results = {}
    for task_root in sorted(path for path in t04_ood_root.iterdir() if path.is_dir()):
        g_costs = collect_costs(task_root / "raw" / "G")
        e1_costs = collect_costs(task_root / "raw" / "E1")
        if not len(g_costs) or not len(e1_costs):
            continue
        paired = min(len(g_costs), len(e1_costs))
        stats = paired_bootstrap(g_costs[:paired], e1_costs[:paired])
        low, high = stats["absolute_difference_ci95"]
        point = stats["mean_absolute_difference"]
        status = "paper_ready" if point < 0 and high < 0 else "unclear"
        results[task_root.name] = {**stats, "status": status}
    payload = {
        "source": str(t04_ood_root),
        "tasks": results,
    }
    _write_json(output / "t05b_results.json", payload)
    return payload


def run_t05c(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int,
    seed: int,
) -> dict[str, Any]:
    import torch

    from .data import load_runtime, problem_specs

    results = {}
    for problem in T05_PROBLEMS:
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=E1_BATCH_SIZE,
            device=torch.device(f"cuda:{device_index}"),
        )
        root = run_dir / "t05c" / problem
        g = _run_g_subset(
            runtime=runtime,
            root=root / "G_beta_0",
            start=0,
            count=SCREEN_INSTANCES,
            seed=seed,
        )
        e1 = _run_e1_subset(
            runtime=runtime,
            root=root / "E1_beta_0",
            start=0,
            count=SCREEN_INSTANCES,
            rounds=T05_ROUNDS[problem],
            seed=seed,
            beta=0.0,
        )
        improvement = (g["mean_cost"] - e1["mean_cost"]) / g["mean_cost"] * 100.0
        threshold = ATSP_SCREEN_THRESHOLD if problem == "atsp" else ACVRP_SCREEN_THRESHOLD
        results[problem] = {
            "G": g,
            "E1": e1,
            "improvement_percent": improvement,
            "threshold_percent": threshold,
            "status": "pass" if improvement >= threshold else "fail",
        }
        _write_json(run_dir / "t05c_results.json", {"seed": seed, "problems": results})
        torch.cuda.empty_cache()
    return {"seed": seed, "problems": results}


def run_t05d(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int,
    seed: int,
    problems: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    import torch

    from .data import load_runtime, problem_specs

    t05c = json.loads((run_dir / "t05c_results.json").read_text())
    passing = tuple(problem for problem, result in t05c["problems"].items() if result["status"] == "pass")
    selected = problems if problems is not None else passing
    if not selected:
        payload = {"seed": seed, "problems": {}, "status": "not_run"}
        _write_json(run_dir / "t05d_results.json", payload)
        return payload

    results = {}
    for problem in selected:
        if problem not in passing:
            raise ValueError(f"T05D requested {problem}, but it did not pass T05C")
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=E1_BATCH_SIZE,
            device=torch.device(f"cuda:{device_index}"),
        )
        root = run_dir / "t05d" / problem
        e1_prior = _run_e1_subset(
            runtime=runtime,
            root=root / f"E1_beta_{PRIOR_BETA:g}",
            start=0,
            count=SCREEN_INSTANCES,
            rounds=T05_ROUNDS[problem],
            seed=seed,
            beta=PRIOR_BETA,
        )
        baseline = collect_costs(run_dir / "t05c" / problem / "E1_beta_0" / "E1")
        variant = collect_costs(root / f"E1_beta_{PRIOR_BETA:g}" / "E1")
        stats = paired_bootstrap(baseline, variant)
        improvement = -stats["mean_relative_difference_percent"]
        results[problem] = {
            "baseline": {"mean_cost": float(baseline.mean())},
            "prior": e1_prior,
            "paired": stats,
            "improvement_percent": improvement,
            "threshold_percent": PRIOR_SCREEN_THRESHOLD,
            "status": "pass" if improvement >= PRIOR_SCREEN_THRESHOLD else "fail",
        }
        _write_json(
            run_dir / "t05d_results.json",
            {"seed": seed, "beta": PRIOR_BETA, "problems": results},
        )
        torch.cuda.empty_cache()
    return {"seed": seed, "beta": PRIOR_BETA, "problems": results}


def run_t05e(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int,
    seed: int,
    problems: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    import torch

    from .data import load_runtime, problem_specs

    t05d = json.loads((run_dir / "t05d_results.json").read_text())
    passing = tuple(
        problem for problem, result in t05d.get("problems", {}).items() if result["status"] == "pass"
    )
    selected = problems if problems is not None else passing
    if not selected:
        payload = {"seed": seed, "problems": {}, "status": "not_run"}
        _write_json(run_dir / "t05e_results.json", payload)
        return payload

    results = {}
    for problem in selected:
        if problem not in passing:
            raise ValueError(f"T05E requested {problem}, but it did not pass T05D")
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=E1_BATCH_SIZE,
            device=torch.device(f"cuda:{device_index}"),
        )
        root = run_dir / "t05e" / problem
        baseline = _run_e1_subset(
            runtime=runtime,
            root=root / "E1_beta_0",
            start=SCREEN_INSTANCES,
            count=CONFIRM_INSTANCES,
            rounds=T05_ROUNDS[problem],
            seed=seed,
            beta=0.0,
        )
        prior = _run_e1_subset(
            runtime=runtime,
            root=root / f"E1_beta_{PRIOR_BETA:g}",
            start=SCREEN_INSTANCES,
            count=CONFIRM_INSTANCES,
            rounds=T05_ROUNDS[problem],
            seed=seed,
            beta=PRIOR_BETA,
        )
        baseline_costs = collect_costs(root / "E1_beta_0" / "E1")
        prior_costs = collect_costs(root / f"E1_beta_{PRIOR_BETA:g}" / "E1")
        stats = paired_bootstrap(baseline_costs, prior_costs)
        improvement = -stats["mean_relative_difference_percent"]
        results[problem] = {
            "baseline": baseline,
            "prior": prior,
            "paired": stats,
            "improvement_percent": improvement,
            "threshold_percent": PRIOR_CONFIRM_THRESHOLD,
            "status": "pass" if improvement >= PRIOR_CONFIRM_THRESHOLD else "fail",
        }
        _write_json(
            run_dir / "t05e_results.json",
            {"seed": seed, "beta": PRIOR_BETA, "problems": results},
        )
        torch.cuda.empty_cache()
    return {"seed": seed, "beta": PRIOR_BETA, "problems": results}


def write_per_instance_csvs(run_dir: Path) -> None:
    rows = []
    for path in sorted(run_dir.glob("t05*/**/batch_*.npz")):
        with np.load(path) as payload:
            costs = payload["costs"]
            indices = payload["instance_indices"]
        relative = path.relative_to(run_dir)
        for cost, instance in zip(costs, indices, strict=False):
            rows.append(
                {
                    "source": str(relative),
                    "instance_index": int(instance),
                    "cost": f"{float(cost):.6f}",
                }
            )
    output = run_dir / "per_instance_costs.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "instance_index", "cost"])
        writer.writeheader()
        writer.writerows(rows)


def finalize_t05(run_dir: Path) -> dict[str, Any]:
    def load(name: str) -> Any:
        path = run_dir / name
        return json.loads(path.read_text()) if path.exists() else {"status": "not_run"}

    payload = {
        "T05A": load("t05a_results.json"),
        "T05B": load("t05b_results.json"),
        "T05C": load("t05c_results.json"),
        "T05D": load("t05d_results.json"),
        "T05E": load("t05e_results.json"),
        "thresholds": {
            "T05C_atsp_percent": ATSP_SCREEN_THRESHOLD,
            "T05C_acvrp_percent": ACVRP_SCREEN_THRESHOLD,
            "T05D_percent": PRIOR_SCREEN_THRESHOLD,
            "T05E_percent": PRIOR_CONFIRM_THRESHOLD,
            "prior_beta": PRIOR_BETA,
        },
    }
    _write_json(run_dir / "gates.json", payload)
    lines = [
        "# T05 Results",
        "",
        "## T05A Provenance",
        "",
        f"Status: `{payload['T05A'].get('status', 'not_run')}`",
        "",
        "## T05B Existing OOD Inference",
        "",
        "| Task | n | E1-G abs | 95% CI abs | E1-G rel | 95% CI rel | Status |",
        "|---|---:|---:|---|---:|---|---|",
    ]
    for task, item in payload["T05B"].get("tasks", {}).items():
        lines.append(
            f"| {task} | {item['instances']} | {item['mean_absolute_difference']:+.6f} | "
            f"[{item['absolute_difference_ci95'][0]:+.6f}, "
            f"{item['absolute_difference_ci95'][1]:+.6f}] | "
            f"{item['mean_relative_difference_percent']:+.3f}% | "
            f"[{item['relative_difference_ci95_percent'][0]:+.3f}%, "
            f"{item['relative_difference_ci95_percent'][1]:+.3f}%] | {item['status']} |"
        )
    lines.extend(
        [
            "",
            "## T05C Seed-1 Reproducibility Screen",
            "",
            "| Problem | G cost | E1 cost | Improvement | Threshold | Status |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for problem, item in payload["T05C"].get("problems", {}).items():
        lines.append(
            f"| {problem} | {item['G']['mean_cost']:.6f} | {item['E1']['mean_cost']:.6f} | "
            f"{item['improvement_percent']:+.3f}% | {item['threshold_percent']:.2f}% | "
            f"{item['status']} |"
        )
    lines.extend(["", "## T05D EAS Prior Screen", ""])
    if not payload["T05D"].get("problems"):
        lines.append("`not_run`")
    else:
        lines.extend(
            [
                "| Problem | No-prior cost | Prior cost | Improvement | Threshold | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for problem, item in payload["T05D"]["problems"].items():
            lines.append(
                f"| {problem} | {item['baseline']['mean_cost']:.6f} | "
                f"{item['prior']['mean_cost']:.6f} | {item['improvement_percent']:+.3f}% | "
                f"{item['threshold_percent']:.2f}% | {item['status']} |"
            )
    lines.extend(["", "## T05E Confirmation", ""])
    if not payload["T05E"].get("problems"):
        lines.append("`not_run`")
    else:
        lines.extend(
            [
                "| Problem | No-prior cost | Prior cost | Improvement | Threshold | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for problem, item in payload["T05E"]["problems"].items():
            lines.append(
                f"| {problem} | {item['baseline']['mean_cost']:.6f} | "
                f"{item['prior']['mean_cost']:.6f} | {item['improvement_percent']:+.3f}% | "
                f"{item['threshold_percent']:.2f}% | {item['status']} |"
            )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `t05b_results.json`",
            "- `t05c_results.json`",
            "- `t05d_results.json`",
            "- `t05e_results.json`",
            "- `per_instance_costs.csv`",
            "- `gates.json`",
            "",
        ]
    )
    (run_dir / "RESULT.md").write_text("\n".join(lines))
    write_per_instance_csvs(run_dir)
    return payload
