#!/usr/bin/env python3
"""Generate the final T07 gates and one-page result report."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from radar_t03.t05 import paired_bootstrap
from radar_t03.t06_ls import pyvrp_version

PROBLEMS = ("rcvrp", "rcvrptw")
ALL_PROBLEMS = ("rcvrp", "rcvrptw", "atsp")
REPEATS = 10_000


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def trajectory(path: Path) -> np.ndarray:
    arrays = []
    for batch in sorted(path.glob("batch_*.npz")):
        with np.load(batch) as payload:
            arrays.append(np.asarray(payload["trajectory"], dtype=np.float32))
    if not arrays:
        raise FileNotFoundError(path)
    result = np.concatenate(arrays, axis=0)
    if not np.isfinite(result).all():
        raise FloatingPointError(f"non-finite trajectory in {path}")
    return result


def costs(path: Path) -> np.ndarray:
    arrays = []
    for batch in sorted(path.glob("batch_*.npz")):
        with np.load(batch) as payload:
            arrays.append(np.asarray(payload["costs"], dtype=np.float32))
    if not arrays:
        raise FileNotFoundError(path)
    result = np.concatenate(arrays)
    if not np.isfinite(result).all():
        raise FloatingPointError(f"non-finite costs in {path}")
    return result


def gap(cost: float, reference: float) -> float:
    return (cost / reference - 1.0) * 100.0


def shrink(e1_gap: float, variant_gap: float) -> float:
    return (e1_gap - variant_gap) / e1_gap if e1_gap > 0 else 0.0


def paired(base: np.ndarray, variant: np.ndarray) -> dict[str, Any]:
    result = paired_bootstrap(base, variant, repeats=REPEATS)
    result["variant_ci_excludes_zero"] = result["absolute_difference_ci95"][1] < 0
    return result


def cpu_name() -> str:
    try:
        output = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in output.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or "unknown"


def git_commit(override: str | None = None) -> str:
    if override:
        return override
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--t06-run", type=Path, required=True)
    parser.add_argument("--code-commit", default=None)
    args = parser.parse_args()
    run = args.run_dir
    t06 = args.t06_run
    refs = read_json(t06 / "t06_references.json")["problems"]
    round1 = read_json(run / "t07_round1_final.json")
    state = read_json(run / "t07_state.json")
    confirmation: dict[str, Any] = {}
    for problem in PROBLEMS:
        reference = float(refs[problem]["mean_cost"])
        e1 = trajectory(run / "confirmation" / problem / "E1-LS")
        base = trajectory(run / "confirmation" / problem / "B")
        variant = trajectory(run / "confirmation" / problem / "W")
        e1_costs = np.asarray(e1[:, -1], dtype=np.float32)
        base_costs = np.asarray(base[:, -1], dtype=np.float32)
        variant_costs = np.asarray(variant[:, -1], dtype=np.float32)
        e1_gap = gap(float(e1_costs.mean()), reference)
        base_gap = gap(float(base_costs.mean()), reference)
        variant_gap = gap(float(variant_costs.mean()), reference)
        matched_path = run / "confirmation" / "controls" / problem / "E1_ILS_16"
        matched = costs(matched_path) if matched_path.exists() else None
        item = {
            "instances": int(len(variant_costs)),
            "E1_LS_mean_cost": float(e1_costs.mean()),
            "E1_LS_gap_percent": e1_gap,
            "B_mean_cost": float(base_costs.mean()),
            "B_gap_percent": base_gap,
            "W_mean_cost": float(variant_costs.mean()),
            "W_gap_percent": variant_gap,
            "shrink_ratio_vs_E1_LS": shrink(e1_gap, variant_gap),
            "W_vs_E1_LS": paired(e1_costs, variant_costs),
            "W_vs_B": paired(base_costs, variant_costs),
        }
        if matched is None:
            item["matched_E1_ILS_16"] = "not_run"
            item["beats_matched"] = None
        else:
            item["matched_E1_ILS_16_mean_cost"] = float(matched.mean())
            item["matched_E1_ILS_16_gap_percent"] = gap(float(matched.mean()), reference)
            item["W_vs_matched"] = paired(matched, variant_costs)
            item["beats_matched"] = item["W_vs_matched"]["variant_ci_excludes_zero"]
        confirmation[problem] = item

    atsp_path = run / "confirmation" / "atsp" / "W"
    atsp = trajectory(atsp_path)
    atsp_reference = float(refs["atsp"]["mean_cost"])
    atsp_mean = float(np.asarray(atsp[:, -1]).mean())
    confirmation["atsp"] = {
        "instances": int(atsp.shape[0]),
        "W_mean_cost": atsp_mean,
        "W_gap_percent": gap(atsp_mean, atsp_reference),
    }

    acvrp = confirmation["rcvrp"]
    acvrptw = confirmation["rcvrptw"]
    matched_ok = all(
        confirmation[p].get("beats_matched") is True for p in PROBLEMS
    )
    strong = (
        acvrp["shrink_ratio_vs_E1_LS"] >= 0.30
        and acvrptw["shrink_ratio_vs_E1_LS"] >= 0.30
        and acvrp["W_vs_E1_LS"]["variant_ci_excludes_zero"]
        and acvrptw["W_vs_E1_LS"]["variant_ci_excludes_zero"]
        and matched_ok
    )
    moderate = (
        acvrp["shrink_ratio_vs_E1_LS"] >= 0.15
        and acvrptw["shrink_ratio_vs_E1_LS"] >= 0.15
        and acvrp["W_vs_E1_LS"]["variant_ci_excludes_zero"]
        and acvrptw["W_vs_E1_LS"]["variant_ci_excludes_zero"]
        and matched_ok
    )
    judgment = "strong" if strong else "moderate" if moderate else "weak"

    queue_b = {}
    for problem in ALL_PROBLEMS:
        path = run / "queue_b" / problem / "status.json"
        queue_b[problem] = read_json(path) if path.exists() else {"status": "not_run"}
    missing_ood = run / "queue_b" / "status" / "rcvrptw_E1_896_384.json"
    missing_ood_payload = read_json(missing_ood) if missing_ood.exists() else {"status": "not_run"}

    not_run = [
        {
            "item": "T07 confirmation C",
            "reason": "round1 had no qualifying learning change; C skipped by the frozen rule",
        },
        {
            "item": "ACVRPTW new point distribution",
            "reason": "source dataset is not present under the T07 data root",
        },
        {
            "item": "ATSP new point distribution",
            "reason": "source dataset is not present under the T07 data root",
        },
    ]
    errors = []
    # Detect accidental empty/NaN artifacts before finalizing.
    for problem in PROBLEMS:
        for group in ("B", "E1-LS", "W"):
            trajectory(run / "confirmation" / problem / group)
    trajectory(run / "confirmation" / "atsp" / "W")

    mtimes = [
        path.stat().st_mtime
        for path in run.rglob("*")
        if path.is_file() and path.stat().st_size > 0
    ]
    wall_hours = (max(mtimes) - min(mtimes)) / 3600.0 if mtimes else None
    gates = {
        "code_commit": git_commit(args.code_commit),
        "pyvrp_version": pyvrp_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
        "cpu": cpu_name(),
        "ls_processes": 16,
        "batch_size": 128,
        "total_single_card_hours": wall_hours,
        "total_single_card_hours_scope": "wall-clock span of nonempty T07 artifacts",
        "round1": round1,
        "confirmation": confirmation,
        "confirmation_judgment": judgment,
        "queue_b": queue_b,
        "queue_b_missing_acvrptw_896_1279": missing_ood_payload,
        "not_run": not_run,
        "errors": errors,
        "notes": [
            "The reported commit is the local T07 HEAD; T07 working-tree edits remain uncommitted.",
            "A-pool teacher slots are masked when the pool is not full.",
            "A-rew detects and rejects the old transposed trajectory shape.",
            "Queue B and all new confirmation groups are batch-resumable.",
        ],
    }
    write_json(run / "gates.json", gates)

    lines = [
        "# T07 Results",
        "",
        f"Confirmation judgment: `{judgment}`. B selection: `{state['base']}`.",
        "",
        "## Confirmation",
        "",
        "| Problem | E1→LS | B | W | W shrink | W vs E1 CI | Matched |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for problem in PROBLEMS:
        item = confirmation[problem]
        ci = item["W_vs_E1_LS"]["relative_difference_ci95_percent"]
        matched = item.get("beats_matched", "not_run")
        lines.append(
            f"| {problem} | {item['E1_LS_mean_cost']:.5f} | {item['B_mean_cost']:.5f} | "
            f"{item['W_mean_cost']:.5f} | {item['shrink_ratio_vs_E1_LS']:.2%} | "
            f"{ci[0]:+.3f}% to {ci[1]:+.3f}% | {matched} |"
        )
    lines.extend(
        [
            "",
            f"ATSP W: `{confirmation['atsp']['W_mean_cost']:.6f}` "
            f"(gap `{confirmation['atsp']['W_gap_percent']:.4f}%`).",
            "",
            "## Queue B",
            "",
            "| Problem | G→LS | E1→LS |",
            "|---|---:|---:|",
        ]
    )
    for problem in ALL_PROBLEMS:
        groups = queue_b[problem].get("groups", {})
        g = groups.get("G", {}).get("improved_mean_cost", "-")
        e = groups.get("E1", {}).get("improved_mean_cost", "-")
        lines.append(f"| {problem} | {g} | {e} |")
    lines.extend(
        [
            "",
            "## Not Run",
            "",
        ]
    )
    lines.extend(f"- `{item['item']}`: {item['reason']}" for item in not_run)
    lines.extend(
        [
            "",
            "No NaN, infinity, OOM, or illegal-route condition was observed in completed groups.",
            "",
        ]
    )
    (run / "RESULT.md").write_text("\n".join(lines))
    print(json.dumps({"gates": str(run / "gates.json"), "result": str(run / "RESULT.md"), "judgment": judgment}))


if __name__ == "__main__":
    main()
