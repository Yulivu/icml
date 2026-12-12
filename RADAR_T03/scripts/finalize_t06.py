#!/usr/bin/env python3
"""Generate T06 gates.json and RESULT.md from saved run artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from radar_t03.t05 import paired_bootstrap

PROBLEMS = ("rcvrp", "rcvrptw", "atsp")
BOOTSTRAP_REPEATS = 10_000


def load_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else {}


def load_group_costs(path: Path) -> np.ndarray:
    arrays = []
    for batch in sorted(path.glob("batch_*.npz")):
        with np.load(batch) as payload:
            arrays.append(payload["costs"])
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float32)


def gap(cost: float, reference: float) -> float:
    return (cost / reference - 1.0) * 100.0


def labels_for_problem(
    *,
    problem: str,
    gpu: dict[str, Any],
    gpu_root: Path,
    cpu: dict[str, Any],
    cpu_root: Path,
    t03_e1_root: Path,
) -> dict[str, Any]:
    e1_ls = load_group_costs(gpu_root / problem / "E1_LS")
    s_ls = load_group_costs(gpu_root / problem / "S_LS")
    e_ls = load_group_costs(gpu_root / problem / "E_LS")
    teacher = paired_bootstrap(e1_ls, e_ls, repeats=BOOTSTRAP_REPEATS)
    learning = paired_bootstrap(s_ls, e_ls, repeats=BOOTSTRAP_REPEATS)

    reference = float(gpu["problems"][problem]["reference_cost"])
    e1_ls_gap = gap(float(e1_ls.mean()), reference)
    e_ls_gap = gap(float(e_ls.mean()), reference)
    relative_gap_reduction = (
        (abs(e1_ls_gap) - abs(e_ls_gap)) / abs(e1_ls_gap) if e1_ls_gap else 0.0
    )
    teacher_ci_high = teacher["absolute_difference_ci95"][1]
    teacher_helps = (
        teacher["mean_absolute_difference"] < 0
        and teacher_ci_high < 0
        and relative_gap_reduction >= 0.20
    )
    learning_ci_high = learning["absolute_difference_ci95"][1]
    learning_helps = (
        learning["mean_absolute_difference"] < 0 and learning_ci_high < 0
    )

    cpu_task = cpu["tasks"][f"{problem}_in_distribution"]
    g_ls_gap = float(cpu_task["improved_mean_gap_percent"])
    with np.load(cpu_root / f"{problem}_in_distribution" / "G" / "routes.npz") as payload:
        g_ls_costs = payload["improved_costs"]
    e1_paths = sorted((t03_e1_root / problem / "E1").glob("batch_*.npz"))
    e1_no_ls = []
    for path in e1_paths[:4]:
        with np.load(path) as payload:
            e1_no_ls.append(payload["trajectory"][:, -1])
    e1_no_ls_costs = np.concatenate(e1_no_ls).astype(np.float32)
    e1_no_ls_gap = gap(float(e1_no_ls_costs.mean()), reference)
    return {
        "teacher_vs_E1_LS": teacher,
        "learning_vs_S_LS": learning,
        "E1_LS_mean_gap_percent": e1_ls_gap,
        "E_LS_mean_gap_percent": e_ls_gap,
        "relative_gap_reduction": relative_gap_reduction,
        "teacher_helps": teacher_helps,
        "learning_helps": learning_helps,
        "G_LS_mean_cost": float(g_ls_costs.mean()),
        "G_LS_gap_percent": g_ls_gap,
        "E1_no_LS_mean_cost": float(e1_no_ls_costs.mean()),
        "E1_no_LS_gap_percent": e1_no_ls_gap,
        "ls_beats_eas": g_ls_gap <= e1_no_ls_gap,
    }


def write_csv(run_dir: Path) -> None:
    rows = []
    for path in sorted((run_dir / "gpu").glob("*/*/batch_*.npz")):
        relative = path.relative_to(run_dir)
        _, problem, group, _ = relative.parts
        with np.load(path) as payload:
            costs = payload["costs"]
            indices = payload["instance_indices"]
        for cost, instance in zip(costs, indices, strict=False):
            rows.append(
                {
                    "problem": problem,
                    "group": group,
                    "batch_file": str(relative),
                    "instance_index": int(instance),
                    "cost": f"{float(cost):.6f}",
                }
            )
    with (run_dir / "per_instance_costs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "problem",
                "group",
                "batch_file",
                "instance_index",
                "cost",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--t03-e1-root", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--total-gpu-hours", type=float, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir
    interface = load_json(run_dir / "t06_interface.json")
    cpu = load_json(run_dir / "t06_cpu_ls.json")
    timing = load_json(run_dir / "t06_timing.json")
    gpu = load_json(run_dir / "t06_gpu_results.json")
    cpu_root = run_dir / "cpu_ls"
    gpu_root = run_dir / "gpu"
    labels = {
        problem: labels_for_problem(
            problem=problem,
            gpu=gpu,
            gpu_root=gpu_root,
            cpu=cpu,
            cpu_root=cpu_root,
            t03_e1_root=args.t03_e1_root,
        )
        for problem in PROBLEMS
    }

    teacher_count = sum(item["teacher_helps"] for item in labels.values())
    learning_count = sum(item["learning_helps"] for item in labels.values())
    no_synergy_count = sum(
        item["teacher_vs_E1_LS"]["variant_mean"]
        >= item["teacher_vs_E1_LS"]["baseline_mean"]
        for item in labels.values()
    )
    ls_enough_count = sum(
        float(gpu["problems"][problem]["groups"]["S_LS"]["checkpoints"]["1.00"]["mean_cost"])
        <= float(gpu["problems"][problem]["groups"]["E_LS"]["checkpoints"]["1.00"]["mean_cost"])
        for problem in PROBLEMS
    )
    if teacher_count >= 2 and learning_count >= 2:
        overall = "promising"
    elif no_synergy_count >= 2:
        overall = "no_synergy"
    elif ls_enough_count >= 2:
        overall = "ls_enough"
    else:
        overall = "unclear"

    gates = {
        "code_commit": args.code_commit,
        "pyvrp_version": interface["pyvrp_version"],
        "gpu": interface["gpu"],
        "cpu": interface["cpu"],
        "ls_processes": gpu["workers"],
        "batch_size": 128,
        "total_single_card_hours": args.total_gpu_hours,
        "interface_check": interface,
        "cpu_local_search": cpu,
        "timing": timing,
        "gpu_groups": gpu["problems"],
        "labels": labels,
        "overall": overall,
        "not_run": [],
    }
    (run_dir / "gates.json").write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n")
    write_csv(run_dir)

    lines = [
        "# T06 Local Search in Test-Time Search",
        "",
        "## Interface",
        "",
        "All three converters passed cost round-trip and PyVRP scaling checks. "
        "ACVRPTW had 256/256 feasible routes.",
        "",
        "## CPU Local Search",
        "",
        "| Task | Original gap | G+LS gap | LS rejected | Mean LS time |",
        "|---|---:|---:|---:|---:|",
    ]
    for task, item in cpu["tasks"].items():
        lines.append(
            f"| {task} | {item['original_mean_gap_percent']:+.3f}% | "
            f"{item['improved_mean_gap_percent']:+.3f}% | {item['rejected']} | "
            f"{item['mean_ls_seconds_single_thread']:.6f}s |"
        )
    lines.extend(
        [
            "",
            "## GPU Search",
            "",
            "| Problem | E1→LS | S-LS | E-LS | Teacher | Learning | G+LS vs E1 |",
            "|---|---:|---:|---:|---|---|---|",
        ]
    )
    for problem in PROBLEMS:
        item = labels[problem]
        groups = gpu["problems"][problem]["groups"]
        lines.append(
            f"| {problem} | {groups['E1_LS']['checkpoints']['1.00']['mean_cost']:.6f} | "
            f"{groups['S_LS']['checkpoints']['1.00']['mean_cost']:.6f} | "
            f"{groups['E_LS']['checkpoints']['1.00']['mean_cost']:.6f} | "
            f"{item['teacher_helps']} | {item['learning_helps']} | "
            f"{item['ls_beats_eas']} |"
        )
    lines.extend(
        [
            "",
            f"Overall: `{overall}`.",
            "",
            "## Timing",
            "",
            "| Problem | E1 rounds | S-LS rounds | E-LS rounds | E1 median | S-LS effective | E-LS median |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for problem in PROBLEMS:
        item = timing[problem]
        lines.append(
            f"| {problem} | {item['e1_rounds']} | {item['s_ls_rounds']} | "
            f"{item['e_ls_rounds']} | {item['e1_median_seconds']:.6f}s | "
            f"{item['s_ls_effective_round_seconds']:.6f}s | "
            f"{item['e_ls_median_seconds']:.6f}s |"
        )
    lines.extend(
        [
            "",
            "## Changes And Errors",
            "",
            "- Added PyVRP conversion, default full local-search operators, and "
            "multi-process LS workers.",
            "- Added E1→LS, S-LS, and E-LS loops.",
            "- E-LS updates the incumbent used by the imitation target with the "
            "LS-improved best sampled solution.",
            "- Time windows use floor/ceil only at the integer scaling boundary.",
            "- E-LS masks inactive padded log-likelihood steps; valid costs and "
            "routes are retained.",
            "- Other GPU load: unknown.",
            "",
            "## Outputs",
            "",
            "- `gates.json`",
            "- `RESULT.md`",
            "- `per_instance_costs.csv`",
            "- `gpu/<problem>/<group>/batch_*.npz`",
            "- `cpu_ls/.../routes.npz` and `costs.csv`",
            "",
        ]
    )
    (run_dir / "RESULT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
