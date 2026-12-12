#!/usr/bin/env python3
"""Aggregate T07 round-one groups without changing the frozen decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from radar_t03.aggregate import checkpoint_rounds
from radar_t03.t05 import paired_bootstrap

PROBLEMS = ("rcvrp", "rcvrptw")
GROUPS = ("A-pool", "A-rew", "A-ils4", "A-ils16")
REPEATS = 10_000


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_trajectory(root: Path, problem: str, group: str) -> np.ndarray:
    arrays = []
    for path in sorted((root / problem / group).glob("batch_*.npz")):
        with np.load(path) as payload:
            arrays.append(np.asarray(payload["trajectory"], dtype=np.float32))
    if not arrays:
        raise FileNotFoundError(f"no batches for {problem}/{group} under {root}")
    trajectory = np.concatenate(arrays, axis=0)
    if trajectory.shape[0] != 256:
        raise ValueError(f"{problem}/{group} has {trajectory.shape[0]} instances, expected 256")
    if not np.isfinite(trajectory).all():
        raise FloatingPointError(f"{problem}/{group} contains non-finite costs")
    return trajectory


def load_control(root: Path, problem: str, factor: int) -> np.ndarray | None:
    directory = root / problem / f"E1_ILS_{factor}"
    paths = sorted(directory.glob("batch_*.npz"))
    if not paths:
        return None
    arrays = []
    for path in paths:
        with np.load(path) as payload:
            arrays.append(np.asarray(payload["costs"], dtype=np.float32))
    costs = np.concatenate(arrays)
    return costs if len(costs) == 256 else None


def final_costs(trajectory: np.ndarray) -> np.ndarray:
    return np.asarray(trajectory[:, -1], dtype=np.float32)


def gap(cost: float, reference: float) -> float:
    return (cost / reference - 1.0) * 100.0


def shrink(e1_ls_gap: float, variant_gap: float) -> float:
    return (e1_ls_gap - variant_gap) / e1_ls_gap if e1_ls_gap > 0 else 0.0


def summary(trajectory: np.ndarray, reference: float) -> dict[str, Any]:
    points = {}
    for fraction, round_index in checkpoint_rounds(trajectory.shape[1]).items():
        mean = float(trajectory[:, round_index - 1].mean())
        points[fraction] = {
            "round": round_index,
            "mean_cost": mean,
            "gap_percent": gap(mean, reference),
        }
    return {
        "rounds": int(trajectory.shape[1]),
        "checkpoints": points,
        "final_mean_cost": float(final_costs(trajectory).mean()),
        "final_gap_percent": gap(float(final_costs(trajectory).mean()), reference),
    }


def paired(baseline: np.ndarray, variant: np.ndarray) -> dict[str, Any]:
    result = paired_bootstrap(baseline, variant, repeats=REPEATS)
    result["variant_lower_ci_excludes_zero"] = result["absolute_difference_ci95"][1] < 0
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--t06-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    run = args.run_dir
    t06 = args.t06_run
    output_path = args.output or (run / "t07_round1_final.json")
    references = load_json(t06 / "t06_references.json")["problems"]
    output: dict[str, Any] = {
        "references": {
            problem: float(references[problem]["mean_cost"]) for problem in PROBLEMS
        },
        "problems": {},
        "round1": {},
    }

    for problem in PROBLEMS:
        reference = float(references[problem]["mean_cost"])
        e1_ls = load_trajectory(t06 / "gpu", problem, "E1_LS")
        base = load_trajectory(t06 / "supplement" / "gpu", problem, "E_LS_k8")
        e1_final = final_costs(e1_ls)
        base_final = final_costs(base)
        e1_gap = gap(float(e1_final.mean()), reference)
        base_gap = gap(float(base_final.mean()), reference)
        problem_result: dict[str, Any] = {
            "E1_LS": summary(e1_ls, reference),
            "B": {
                **summary(base, reference),
                "shrink_ratio": shrink(e1_gap, base_gap),
            },
            "variants": {},
        }
        for group in GROUPS:
            trajectory = load_trajectory(run / "round1", problem, group)
            group_summary = summary(trajectory, reference)
            group_summary["shrink_ratio"] = shrink(
                e1_gap,
                float(group_summary["final_gap_percent"]),
            )
            group_summary["vs_E1_LS"] = paired(e1_final, final_costs(trajectory))
            group_summary["vs_B"] = paired(base_final, final_costs(trajectory))
            group_summary["beats_B"] = group_summary["vs_B"][
                "variant_lower_ci_excludes_zero"
            ]
            if group.startswith("A-ils"):
                factor = int(group.removeprefix("A-ils"))
                control = load_control(run / "controls", problem, factor)
                if control is None:
                    group_summary["beats_matched"] = None
                    group_summary["matched_control"] = "not_run"
                else:
                    matched = paired(control, final_costs(trajectory))
                    group_summary["vs_matched_E1_ILS"] = matched
                    group_summary["beats_matched"] = matched[
                        "variant_lower_ci_excludes_zero"
                    ]
                    group_summary["matched_control"] = f"E1_ILS_{factor}"
            problem_result["variants"][group] = group_summary

        output["problems"][problem] = problem_result

    qualified = {}
    for group in GROUPS:
        values = [output["problems"][problem]["variants"][group] for problem in PROBLEMS]
        qualified[group] = all(item["beats_B"] for item in values)
        if group.startswith("A-ils"):
            qualified[group] = qualified[group] and all(
                item["beats_matched"] is True for item in values
            )
    output["round1"]["qualified"] = qualified
    learning = [group for group in ("A-pool", "A-rew") if qualified[group]]
    teachers = [group for group in ("A-ils4", "A-ils16") if qualified[group]]
    output["round1"]["learning_candidates"] = learning
    output["round1"]["teacher_candidates"] = teachers
    output["round1"]["C_status"] = "not_run"
    output["round1"]["W_candidate"] = None

    candidates = {"B": 0.5 * sum(
        output["problems"][problem]["B"]["shrink_ratio"] for problem in PROBLEMS
    )}
    for group in GROUPS:
        if qualified[group]:
            candidates[group] = 0.5 * sum(
                output["problems"][problem]["variants"][group]["shrink_ratio"]
                for problem in PROBLEMS
            )
    if candidates:
        output["round1"]["W_candidate"] = max(candidates, key=candidates.get)
        output["round1"]["selection_scores"] = candidates

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(output_path)


if __name__ == "__main__":
    main()
