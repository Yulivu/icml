#!/usr/bin/env python3
"""Generate T06 supplement gates and result summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from radar_t03.t05 import paired_bootstrap

PROBLEMS = ("rcvrp", "rcvrptw", "atsp")
TUNING = ("rcvrp", "rcvrptw")
REPEATS = 10_000


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def costs_at(root: Path, problem: str, group: str) -> np.ndarray:
    arrays = []
    for path in sorted((root / problem / group).glob("batch_*.npz")):
        with np.load(path) as payload:
            arrays.append(payload["costs"])
    return np.concatenate(arrays)


def trajectory_at(root: Path, problem: str, group: str) -> np.ndarray:
    arrays = []
    for path in sorted((root / problem / group).glob("batch_*.npz")):
        with np.load(path) as payload:
            arrays.append(payload["trajectory"])
    return np.concatenate(arrays)


def gap(cost: float, reference: float) -> float:
    return (cost / reference - 1.0) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--t03-e1-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    refs = load_json(run / "t06_references.json")["problems"]
    cpu = load_json(run / "t06_cpu_ls.json")
    output: dict[str, Any] = {"references": refs, "t06_recomputed": {}, "supplement": {}}

    for problem in PROBLEMS:
        reference = float(refs[problem]["mean_cost"])
        e1_ls = costs_at(run / "gpu", problem, "E1_LS")
        s_ls = costs_at(run / "gpu", problem, "S_LS")
        e_ls = costs_at(run / "gpu", problem, "E_LS")
        teacher = paired_bootstrap(e1_ls, e_ls, repeats=REPEATS)
        learning = paired_bootstrap(s_ls, e_ls, repeats=REPEATS)
        e1_ls_gap = gap(float(e1_ls.mean()), reference)
        e_ls_gap = gap(float(e_ls.mean()), reference)
        shrink = (e1_ls_gap - e_ls_gap) / e1_ls_gap if e1_ls_gap > 0 else 0.0
        cpu_task = cpu["tasks"][f"{problem}_in_distribution"]
        e1_paths = sorted((args.t03_e1_root / problem / "E1").glob("batch_*.npz"))
        e1_base = np.concatenate([np.load(path)["trajectory"][:, -1] for path in e1_paths[:4]]).astype(
            np.float32
        )
        cpu_task["reference_mean_cost"] = reference
        cpu_task["original_mean_gap_percent"] = gap(cpu_task["original_mean_cost"], reference)
        cpu_task["improved_mean_gap_percent"] = gap(cpu_task["improved_mean_cost"], reference)
        output["t06_recomputed"][problem] = {
            "E1_before_LS_mean_cost": float(e1_base.mean()),
            "E1_before_LS_gap_percent": gap(float(e1_base.mean()), reference),
            "E1_LS_mean_cost": float(e1_ls.mean()),
            "E1_LS_gap_percent": e1_ls_gap,
            "S_LS_mean_cost": float(s_ls.mean()),
            "S_LS_gap_percent": gap(float(s_ls.mean()), reference),
            "E_LS_mean_cost": float(e_ls.mean()),
            "E_LS_gap_percent": e_ls_gap,
            "teacher_helps": teacher["absolute_difference_ci95"][1] < 0 and shrink >= 0.20,
            "learning_helps": learning["absolute_difference_ci95"][1] < 0,
            "ls_beats_eas": cpu_task["improved_mean_gap_percent"] <= gap(float(e1_base.mean()), reference),
            "G_LS_mean_cost": cpu_task["improved_mean_cost"],
            "E1_mean_cost": float(e1_base.mean()),
            "teacher_bootstrap": teacher,
            "learning_bootstrap": learning,
        }

    best_by_problem = {}
    for problem in TUNING:
        candidates = {}
        base_gap = output["t06_recomputed"][problem]["E1_LS_gap_percent"]
        for name in (
            "E_LS",
            "E_LS_lambda4",
            "E_LS_lambda16",
            "E_LS_k8",
        ):
            costs = (
                costs_at(run / "gpu", problem, "E_LS")
                if name == "E_LS"
                else costs_at(run / "supplement" / "gpu", problem, name)
            )
            variant_gap = gap(float(costs.mean()), float(refs[problem]["mean_cost"]))
            candidates[name] = {
                "mean_cost": float(costs.mean()),
                "gap_percent": variant_gap,
                "shrink_ratio": (base_gap - variant_gap) / base_gap,
                "bootstrap_vs_E1_LS": paired_bootstrap(
                    costs_at(run / "gpu", problem, "E1_LS"),
                    costs,
                    repeats=REPEATS,
                ),
            }
        best_by_problem[problem] = candidates
    averages = {}
    for name in best_by_problem["rcvrp"]:
        averages[name] = float(
            np.mean(
                [
                    best_by_problem["rcvrp"][name]["shrink_ratio"],
                    best_by_problem["rcvrptw"][name]["shrink_ratio"],
                ]
            )
        )
    best = max(averages, key=averages.get)
    output["supplement"] = {
        "candidates": best_by_problem,
        "candidate_average_shrink": averages,
        "best": best,
    }
    distill = {}
    for problem in TUNING:
        e_ls = costs_at(run / "gpu", problem, "E_LS")
        nd = costs_at(run / "supplement" / "gpu", problem, "E_LS_nd")
        stats = paired_bootstrap(nd, e_ls, repeats=REPEATS)
        distill[problem] = {
            "e_ls_vs_nd": stats,
            "distill_helps": stats["absolute_difference_ci95"][1] < 0,
        }
    output["supplement"]["distill"] = distill
    output["supplement"]["strength"] = (
        "strong"
        if all(best_by_problem[p][best]["shrink_ratio"] >= 0.30 for p in TUNING)
        and all(
            best_by_problem[p][best]["bootstrap_vs_E1_LS"]["absolute_difference_ci95"][1] < 0 for p in TUNING
        )
        else "moderate"
        if all(best_by_problem[p][best]["shrink_ratio"] >= 0.15 for p in TUNING)
        and all(
            best_by_problem[p][best]["bootstrap_vs_E1_LS"]["absolute_difference_ci95"][1] < 0 for p in TUNING
        )
        else "weak"
    )

    ood_ref = 118.513
    output["ood_acvrptw_896"] = {}
    for group in ("G", "E1"):
        key = f"rcvrptw_new_cities_{group}"
        item = cpu["tasks"][key]
        output["ood_acvrptw_896"][group] = {
            "mean_cost": item["original_mean_cost"],
            "gap_percent": gap(item["original_mean_cost"], ood_ref),
            "after_ls_mean_cost": item["improved_mean_cost"],
            "after_ls_gap_percent": gap(item["improved_mean_cost"], ood_ref),
        }
    first_reach = {}
    for problem in PROBLEMS:
        e1_ls = trajectory_at(run / "gpu", problem, "E1_LS")
        e_ls = trajectory_at(run / "gpu", problem, "E_LS")
        final_target = float(e1_ls[:, -1].mean())
        first_reach[problem] = next(
            (
                {"fraction": fraction, "round": index + 1, "mean_cost": float(e_ls[:, index].mean())}
                for fraction, index in (
                    ("0.10", max(0, int(e_ls.shape[1] * 0.10) - 1)),
                    ("0.25", max(0, int(e_ls.shape[1] * 0.25) - 1)),
                    ("0.50", max(0, int(e_ls.shape[1] * 0.50) - 1)),
                    ("1.00", e_ls.shape[1] - 1),
                )
                if float(e_ls[:, index].mean()) <= final_target
            ),
            None,
        )
    output["first_reach_E1_LS_final"] = first_reach

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "gates.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    lines = [
        "# T06 Supplement 1",
        "",
        f"Base setting selected by script: `{best}`.",
        "",
        "| Problem | E1 before LS | E1→LS | S-LS | E-LS | G→LS vs E1 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for problem in PROBLEMS:
        item = output["t06_recomputed"][problem]
        lines.append(
            f"| {problem} | {item['E1_before_LS_mean_cost']:.6f} | "
            f"{item['E1_LS_mean_cost']:.6f} | {item['S_LS_mean_cost']:.6f} | "
            f"{item['E_LS_mean_cost']:.6f} | {item['ls_beats_eas']} |"
        )
    lines.extend(
        [
            "",
            "## Enhanced E-LS",
            "",
            "| Problem | Variant | Shrink | 95% CI low |",
            "|---|---|---:|---:|",
        ]
    )
    for problem in TUNING:
        for name, item in best_by_problem[problem].items():
            lines.append(
                f"| {problem} | {name} | {item['shrink_ratio']:.3%} | "
                f"{item['bootstrap_vs_E1_LS']['relative_difference_ci95_percent'][0]:+.3f}% |"
            )
    lines.extend(["", f"Supplement strength: `{output['supplement']['strength']}`.", ""])
    (args.output_dir / "RESULT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
