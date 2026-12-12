"""Aggregate T03 result curves and apply the frozen decision rule."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT_FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)
EXPECTED_INSTANCES = 1280
SEARCH_BATCH_SIZE = 128
G_BATCH_SIZE = 32
EXPECTED_BATCHES = math.ceil(EXPECTED_INSTANCES / SEARCH_BATCH_SIZE)
REFERENCES = {
    "atsp": {"reference_cost": 38.387, "expected_gap_percent": 0.74},
    "rcvrp": {"reference_cost": 69.739, "expected_gap_percent": 2.61},
    "rcvrptw": {"reference_cost": 118.056, "expected_gap_percent": 2.71},
}


def gap_percent(mean_cost: float, reference_cost: float) -> float:
    return (mean_cost / reference_cost - 1.0) * 100.0


def checkpoint_rounds(total_rounds: int) -> dict[str, int]:
    values = {}
    for fraction in CHECKPOINT_FRACTIONS:
        rounds = max(1, int(np.floor(total_rounds * fraction)))
        values[f"{fraction:.2f}"] = min(rounds, total_rounds)
    return values


def eas_rounds_for(problem_timing: dict[str, Any], group: str) -> int:
    """Read the E1/E2 round count from either timing schema.

    Older files stored `eas_rounds_cached_S[group]` as a bare int; the current
    writer stores `{"S": 200, "E1": n}`. Accept both so a rerun can reuse data
    produced under the previous schema.
    """
    cached = problem_timing.get("eas_rounds_cached_S")
    if cached is not None:
        value = cached.get(group) if isinstance(cached, dict) else cached
        if value is not None:
            return int(value)
    legacy = problem_timing.get("eas_rounds") or {}
    if group in legacy:
        return int(legacy[group])
    # No allocation recorded for this group (e.g. E2 was never timed): zero
    # rounds is the honest answer, not a reason to zero out the whole problem.
    return 0


def eas_round_allocation(
    median_seconds: dict[str, float],
    encoding_seconds: dict[str, float],
    base_rounds: int,
) -> dict[str, Any]:
    """Match S's compute: charge the one-off encoding, then spend it on iterations."""
    ratios: dict[str, float | None] = {"r1": None, "r2": None}
    rounds = {"E1": 0, "E2": 0}
    sampling = median_seconds.get("S")
    if not sampling or sampling <= 0:
        return {"r1": None, "r2": None, "eas_rounds": rounds, "budget_seconds": None}
    budget = base_rounds * sampling
    for group, ratio_key in (("E1", "r1"), ("E2", "r2")):
        iteration = median_seconds.get(group)
        if not iteration or iteration <= 0:
            continue
        ratios[ratio_key] = iteration / sampling
        net = budget - encoding_seconds.get(group, 0.0)
        rounds[group] = max(0, int(math.floor(net / iteration)))
    return {**ratios, "eas_rounds": rounds, "budget_seconds": budget}


def curve_at_fractions(
    trajectory: np.ndarray,
    *,
    total_rounds: int,
    reference_cost: float,
) -> dict[str, Any]:
    """Trajectory shape is [instances, total_rounds] of positive costs."""
    if trajectory.shape[1] != total_rounds:
        raise ValueError(f"Trajectory has {trajectory.shape[1]} rounds, expected {total_rounds}")
    rounds = checkpoint_rounds(total_rounds)
    result = {}
    for fraction, round_count in rounds.items():
        mean_cost = float(trajectory[:, round_count - 1].mean())
        result[fraction] = {
            "round": round_count,
            "mean_cost": mean_cost,
            "gap_percent": gap_percent(mean_cost, reference_cost),
        }
    return result


def repro_label(g_cost: float, problem: str) -> tuple[str, float]:
    expected = REFERENCES[problem]["expected_gap_percent"]
    gap = gap_percent(g_cost, REFERENCES[problem]["reference_cost"])
    return ("pass" if abs(gap - expected) <= 0.3 else "fail"), gap


def decide(results: dict[str, Any]) -> dict[str, Any]:
    reductions = {}
    eas_better = {}
    valid_problem_count = 0
    for problem in REFERENCES:
        entry = results.get(problem, {})
        g = entry.get("G")
        s = entry.get("S")
        eas = entry.get("EAS")
        if not g or not s or not eas:
            reductions[problem] = None
            eas_better[problem] = None
            continue
        g_gap = g["gap_percent"]
        s_gap = s["gap_percent"]
        best_name = min(eas, key=lambda name: eas[name]["gap_percent"])
        best_gap = eas[best_name]["gap_percent"]
        reductions[problem] = (g_gap - best_gap) / g_gap if g_gap else None
        eas_better[problem] = best_gap < s_gap
        valid_problem_count += 1

    promising_count = sum(
        reductions[p] is not None and reductions[p] >= 0.30 and eas_better[p] is True for p in REFERENCES
    )
    search_not_better = valid_problem_count == len(REFERENCES) and all(
        gap is not None and not bool(eas_better[p]) for p, gap in reductions.items()
    )
    if promising_count >= 2:
        overall = "promising"
    elif search_not_better:
        overall = "search_not_better"
    else:
        overall = "unclear"
    return {
        "gap_reduction": reductions,
        "eas_better_than_S": eas_better,
        "promising_problem_count": promising_count,
        "overall": overall,
    }


def write_gates(path: Path, gates: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def write_result(path: Path, gates: dict[str, Any]) -> None:
    lines = [
        "# T03 RADAR Test-Time Search Trend",
        "",
        f"Overall: `{gates['judgment']['overall']}`. Reproduction: `{gates['reproduction']}`.",
        "",
        f"Batch size S/E1/E2: {gates['batch_size']}; G: {gates.get('g_batch_size', '-')}; "
        f"GPU time: {gates['total_single_card_hours']:.3f} single-card hours "
        f"({gates.get('total_single_card_hours_scope', 'sum of measured GPU process time')}).",
        "",
        "| Problem | G gap | S gap | E1 gap | E2 gap | Best EAS reduction | EAS vs S |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for problem in REFERENCES:
        entry = gates["problems"].get(problem, {})
        g = entry.get("G")
        s = entry.get("S")
        e1 = entry.get("E1")
        e2 = entry.get("E2")
        if not g:
            lines.append(f"| {problem} | - | - | - | - | - | not_run |")
            continue
        reduction = gates["judgment"]["gap_reduction"].get(problem)
        better = gates["judgment"]["eas_better_than_S"].get(problem)
        s_gap = f"{s['gap_percent']:.3f}%" if s else "-"
        e1_gap = f"{e1['gap_percent']:.3f}%" if e1 else "-"
        e2_gap = f"{e2['gap_percent']:.3f}%" if e2 else "-"
        lines.append(
            f"| {problem} | {g['gap_percent']:.3f}% | {s_gap} | "
            f"{e1_gap} | {e2_gap} | "
            f"{f'{reduction:.3f}' if reduction is not None else '-'} | "
            f"{'-' if better is None else better} |"
        )
    lines.extend(["", "## Timing Ratios", ""])
    recache_rows = [(problem, gates["problems"].get(problem, {}).get("S_recache")) for problem in REFERENCES]
    if any(isinstance(row, dict) and row.get("available") is not False for _, row in recache_rows):
        lines.append("S with the encoder re-run every round (earlier implementation):")
        lines.append("")
        for problem, row in recache_rows:
            if isinstance(row, dict) and "gap_percent" in row:
                lines.append(f"- {problem}: gap {row['gap_percent']:.3f}%, cost {row['mean_cost']:.4f}")
        lines.append("")
    for problem in REFERENCES:
        timing = gates["timing"].get(problem)
        if not timing:
            lines.append(f"- {problem}: `not_run`.")
            continue
        if "eas_rounds_cached_S" not in timing:
            lines.append(
                f"- {problem}: r1={timing['r1']:.3f}, r2={timing['r2']:.3f}; "
                f"rounds S=200, E1={timing['eas_rounds']['E1']}, E2={timing['eas_rounds']['E2']}."
            )
            continue
        e1_rounds = eas_rounds_for(timing, "E1")
        recache_dir_rounds = timing.get("eas_rounds_recache_S")
        if isinstance(recache_dir_rounds, dict):
            recache_e1 = int(recache_dir_rounds.get("E1", 0))
        else:
            recache_e1 = int(recache_dir_rounds or 0)
        medians = timing["median_seconds"]
        encode = timing.get("encoding_seconds", {})
        lines.append(
            f"- {problem}: S per round (encode once) {medians['S_cached_decode_only']:.3f}s "
            f"+ {encode.get('S_cached', 0):.1f}s encoding amortized = "
            f"{medians['S_cached_effective']:.3f}s; E1 per round {medians['E1']:.3f}s "
            f"(encoding {encode.get('E1', 0):.1f}s). "
            f"r1(cached S)={timing['r1_cached_S']:.3f} -> E1 rounds {e1_rounds}, S 200."
        )
        lines.append(
            f"- {problem}: S per round (encoder re-run every round) {medians['S_recache']:.3f}s; "
            f"r1(recache S)={timing['r1_recache_S']:.3f} -> would have allowed E1 rounds "
            f"{recache_e1}."
        )
    group_seconds = gates.get("group_seconds") or {}
    if any(value is not None for value in group_seconds.values()):
        lines.append("")
        lines.append(
            "Measured group time (reference only): "
            + ", ".join(
                f"{group}={value:.0f}s" if value is not None else f"{group}=n/a"
                for group, value in group_seconds.items()
            )
            + "."
        )
    lines.extend(["", "## EAS Bridge", ""])
    lines.extend(f"- {item}" for item in gates["eas_bridge_changes"])
    lines.extend(["", "## Errors And Changes", ""])
    if gates.get("errors"):
        lines.extend(f"- {item}" for item in gates["errors"])
    else:
        lines.append("- No experiment error recorded.")
    lines.extend(f"- Change: {item}" for item in gates.get("changes", []))
    lines.append(f"- Other GPU load: {gates.get('other_gpu_load', 'unknown')}.")
    if gates.get("not_run"):
        lines.extend(["", "## Not Run", ""])
        lines.extend(f"- {item['group']} {item['problem']}: {item['reason']}" for item in gates["not_run"])
    path.write_text("\n".join(lines) + "\n")
