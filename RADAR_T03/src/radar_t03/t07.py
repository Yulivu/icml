"""T07 selection and shared helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

PROBLEMS = ("rcvrp", "rcvrptw")
CANDIDATES = ("E_LS", "E_LS_lambda4", "E_LS_lambda16", "E_LS_k8", "E_LS_best")


def gap(cost: float, reference: float) -> float:
    return (cost / reference - 1.0) * 100.0


def shrink_ratio(base_gap: float, variant_gap: float) -> float:
    if base_gap <= 0:
        return 0.0
    return (base_gap - variant_gap) / base_gap


def reference_mean(run_dir: Path, problem: str) -> float:
    payload = json.loads((run_dir / "t06_references.json").read_text())
    return float(payload["problems"][problem]["mean_cost"])


def candidate_final_cost(
    *,
    run_dir: Path,
    problem: str,
    candidate: str,
) -> float:
    if candidate == "E_LS":
        payload = json.loads((run_dir / "t06_gpu_results.json").read_text())
        return float(payload["problems"][problem]["groups"]["E_LS"]["checkpoints"]["1.00"]["mean_cost"])
    payload = json.loads((run_dir / "t06_supplement_gpu.json").read_text())
    return float(payload["problems"][problem][candidate]["checkpoints"]["1.00"]["mean_cost"])


def select_base(run_dir: Path) -> dict[str, Any]:
    rows = {}
    for candidate in CANDIDATES:
        try:
            ratios = []
            costs = {}
            for problem in PROBLEMS:
                reference = reference_mean(run_dir, problem)
                t06_gpu = json.loads((run_dir / "t06_gpu_results.json").read_text())
                e1_ls = float(
                    t06_gpu["problems"][problem]["groups"]["E1_LS"]["checkpoints"]["1.00"]["mean_cost"]
                )
                e1_gap = gap(e1_ls, reference)
                candidate_cost = candidate_final_cost(
                    run_dir=run_dir,
                    problem=problem,
                    candidate=candidate,
                )
                candidate_gap = gap(candidate_cost, reference)
                ratios.append(shrink_ratio(e1_gap, candidate_gap))
                costs[problem] = candidate_cost
            rows[candidate] = {
                "mean_shrink_ratio": float(np.mean(ratios)),
                "costs": costs,
            }
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            continue
    if not rows:
        raise RuntimeError("no T06 supplement candidate is available")
    selected = max(rows, key=lambda name: rows[name]["mean_shrink_ratio"])
    return {"selected": selected, "candidates": rows}


BASE_CONFIGS = {
    "E_LS": {"eas_lambda": None, "k": 1},
    "E_LS_lambda4": {"eas_lambda": 0.052, "k": 1},
    "E_LS_lambda16": {"eas_lambda": 0.208, "k": 1},
    "E_LS_k8": {"eas_lambda": None, "k": 8},
}
