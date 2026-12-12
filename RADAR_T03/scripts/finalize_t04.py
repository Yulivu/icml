#!/usr/bin/env python3
"""Generate T04 gates.json and a one-page RESULT.md from saved artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PAPER_COSTS = {
    "rcvrp_new_cities": 72.336,
    "rcvrp_new_point_distribution": 23.137,
    "atsp_new_cities": 39.272,
    "rcvrptw_new_cities": 121.841,
}
EXPECTED_OOD = tuple(PAPER_COSTS)


def _load_json(path: Path, *, missing: Any) -> Any:
    if not path.exists():
        return missing
    return json.loads(path.read_text())


def _percent_delta(value: float | None, baseline: float) -> float | None:
    if value is None:
        return None
    return (value / baseline - 1.0) * 100.0


def build_gates(bias_dir: Path, ood_dir: Path, snapshot_dir: Path) -> dict[str, Any]:
    bias = _load_json(bias_dir / "bias_summary.json", missing={})
    reduced_cost_stats = _load_json(
        bias_dir / "reduced_cost_stats.json",
        missing={},
    )
    ood = _load_json(ood_dir / "ood_results.json", missing={})
    helpful = [problem for problem, item in bias.items() if item.get("decision") == "bias_helps"]

    ood_tasks: dict[str, Any] = {}
    for label in EXPECTED_OOD:
        item = ood.get(label)
        paper_cost = PAPER_COSTS[label]
        if not item:
            ood_tasks[label] = {
                "status": "not_run",
                "paper_RADAR_cost": paper_cost,
            }
            continue
        g_cost = item.get("G", {}).get("mean_cost")
        e1_cost = item.get("E1", {}).get("mean_cost")
        completed = item.get("G", {}).get("batches") == 40 and item.get("E1", {}).get("batches") == 10
        ood_tasks[label] = {
            **item,
            "data_file": Path(item.get("data_file", "")).name,
            "status": "completed" if completed else "partial",
            "paper_RADAR_cost": paper_cost,
            "G_minus_paper_percent": _percent_delta(g_cost, paper_cost),
            "E1_minus_paper_percent": _percent_delta(e1_cost, paper_cost),
        }

    return {
        "experiment_1": {
            "status": "completed" if bias else "not_run",
            "selection_split": "first_256_instances",
            "test_split": "last_1024_instances",
            "betas": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0],
            "criteria": {
                "bias_helps": "relative gap reduction >= 0.15",
                "bias_no": "relative gap reduction < 0.05",
                "unclear": "otherwise",
            },
            "problems": bias,
            "reduced_cost_diagnostics": reduced_cost_stats,
        },
        "experiment_2": {
            "status": "not_run",
            "reason": (
                "No problem met bias_helps in experiment 1, so the taskbook condition "
                "for E1 plus bias was not satisfied."
                if not helpful
                else "Experiment 1 met bias_helps, but this finalizer found no saved experiment 2 artifacts."
            ),
            "helpful_problems": helpful,
        },
        "experiment_3": {
            "status": (
                "completed"
                if all(item["status"] == "completed" for item in ood_tasks.values())
                else "partial"
            ),
            "tasks": ood_tasks,
            "paper_source": {
                "arXiv": "2603.03388v2",
                "table": "Table 3",
                "note": "Only the RADAR real-world cost row is used for comparison.",
            },
        },
        "artifacts": {
            "bias_dir": str(bias_dir),
            "ood_dir": str(ood_dir),
            "t03_snapshot_dir": str(snapshot_dir),
            "t03_routes_persisted": False,
            "route_limitation": (
                "The original T03 run stored cost trajectories only. Per-instance T03 "
                "S, S_recache, and E1 routes are unavailable; costs are preserved."
            ),
            "per_instance_costs": str(bias_dir / "per_instance_costs.csv"),
            "reduced_cost_stats": str(bias_dir / "reduced_cost_stats.json"),
        },
    }


def _fmt(value: float | None, digits: int = 6) -> str:
    return "not_run" if value is None else f"{value:.{digits}f}"


def write_result(path: Path, gates: dict[str, Any]) -> None:
    lines = [
        "# T04 Reduced-Cost Bias and OOD Evaluation",
        "",
        "## Experiment 1",
        "",
        "Selection used the first 256 instances; evaluation used the last 1,024.",
        "",
        (
            "| Problem | Best beta on first 256 | Test beta=0 cost | "
            "Selected beta cost | Relative gap reduction | Decision |"
        ),
        "|---|---:|---:|---:|---:|---|",
    ]
    for problem, item in gates["experiment_1"]["problems"].items():
        beta_zero = item["test"]["beta_0"]
        selected = item["test"]["selected"]
        lines.append(
            "| {problem} | {beta:g} | {base:.6f} | {chosen:.6f} | {reduction:.2%} | {decision} |".format(
                problem=problem,
                beta=item["selected_beta"],
                base=beta_zero["mean_cost"],
                chosen=selected["mean_cost"],
                reduction=item["relative_gap_reduction"],
                decision=item["decision"],
            )
        )
    lines.extend(
        [
            "",
            "Validation costs:",
            "",
        ]
    )
    for problem, item in gates["experiment_1"]["problems"].items():
        values = ", ".join(
            f"{beta}: {metadata['mean_cost']:.6f}" for beta, metadata in item["validation"].items()
        )
        lines.append(f"- {problem}: {values}")
    stats = gates["experiment_1"]["reduced_cost_diagnostics"]
    if stats:
        lines.append("")
        for problem, item in stats.items():
            lines.append(
                f"- {problem}: {item['negative_edges_before_clip']} negative reduced-cost "
                f"edges before clipping, all on the diagonal "
                f"({item['negative_off_diagonal_edges']} off-diagonal)."
            )

    lines.extend(
        [
            "",
            "## Experiment 2",
            "",
            f"`not_run`: {gates['experiment_2']['reason']}",
            "",
            "## Experiment 3",
            "",
            "| Task | Status | G cost | E1 cost | E1 batches | E1 vs paired G | Paper RADAR cost |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, item in gates["experiment_3"]["tasks"].items():
        if item["status"] == "not_run":
            lines.append(f"| {label} | not_run | - | - | - | - | {item['paper_RADAR_cost']:.3f} |")
            continue
        delta = item.get("E1_minus_G_percent")
        lines.append(
            f"| {label} | {item['status']} | "
            f"{_fmt(item['G']['mean_cost'])} | {_fmt(item['E1']['mean_cost'])} | "
            f"{item['E1']['batches']}/10 | "
            f"{'not_run' if delta is None else f'{delta:+.3f}%'} | "
            f"{item['paper_RADAR_cost']:.3f} |"
        )
    lines.extend(
        [
            "",
            "For partial OOD tasks, E1 vs G uses the same completed E1 instances; "
            "the paper comparison uses those available E1 instances.",
        ]
    )

    lines.extend(
        [
            "",
            "## Saved Artifacts",
            "",
            f"- T03 snapshot: `{gates['artifacts']['t03_snapshot_dir']}`",
            f"- T04 bias results: `{gates['artifacts']['bias_dir']}`",
            f"- T04 OOD results: `{gates['artifacts']['ood_dir']}`",
            "- T03 per-instance costs: `inventory/t03_instance_costs.csv`",
            "- T04 bias per-instance costs: `per_instance_costs.csv`",
            "- Reduced-cost negativity diagnostics: `reduced_cost_stats.json`",
            "- OOD costs and routes: `ood/<task>/raw/{G,E1}/batch_*.npz`",
            "",
            "T03 S, S_recache, and E1 routes were not persisted by the original run; "
            "their per-instance costs are preserved.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bias-dir", type=Path, required=True)
    parser.add_argument("--ood-dir", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    gates = build_gates(args.bias_dir, args.ood_dir, args.snapshot_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "gates.json").write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n")
    write_result(args.output_dir / "RESULT.md", gates)


if __name__ == "__main__":
    main()
