"""Finalize T03 gates from complete raw search groups."""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from .aggregate import (
    EXPECTED_BATCHES,
    EXPECTED_INSTANCES,
    G_BATCH_SIZE,
    REFERENCES,
    SEARCH_BATCH_SIZE,
    curve_at_fractions,
    decide,
    eas_rounds_for,
    write_gates,
    write_result,
)

PER_BATCH_SECONDS = re.compile(r"batch \d+ (?:complete|failed) in ([\d.]+)s")


def _load_group(
    raw_root: Path,
    problem: str,
    group: str,
    *,
    round_limit: int | None = None,
) -> tuple[np.ndarray | None, str]:
    directory = raw_root / problem / group
    paths = sorted(directory.glob("batch_*.npz"))
    if len(paths) != EXPECTED_BATCHES:
        return None, f"only {len(paths)}/{EXPECTED_BATCHES} batches completed"
    arrays = []
    for path in paths:
        try:
            with np.load(path) as payload:
                arr = payload["trajectory"]
        except Exception as exc:
            return None, f"{path.name} unreadable: {type(exc).__name__}: {exc}"
        if round_limit is not None:
            if arr.shape[1] < round_limit:
                return None, f"{path.name} has {arr.shape[1]} rounds < required {round_limit}"
            # Batches written under a longer earlier budget are cut back to the
            # frozen horizon, so every batch contributes the same rounds.
            arr = arr[:, :round_limit]
        arrays.append(arr)
    try:
        trajectory = np.concatenate(arrays, axis=0)
    except ValueError as exc:
        return None, f"inconsistent batch shapes: {exc}"
    if trajectory.shape[0] != EXPECTED_INSTANCES:
        return None, f"raw trajectory has {trajectory.shape[0]} instances, expected {EXPECTED_INSTANCES}"
    if not np.isfinite(trajectory).all():
        return None, "raw trajectory contains NaN or infinite costs"
    return trajectory, "complete"


def _group_seconds(run_dir: Path, group: str) -> float | None:
    cached = run_dir / f"seconds_{group}.json"
    cached_value = None
    if cached.exists():
        try:
            cached_value = float(json.loads(cached.read_text())["seconds"])
        except (KeyError, ValueError, json.JSONDecodeError):
            cached_value = None
    log_path = run_dir / f"run_group_{group}.log"
    if not log_path.exists():
        return cached_value
    total = 0.0
    counted = 0
    for line in log_path.read_text(errors="replace").splitlines():
        match = PER_BATCH_SECONDS.search(line)
        if match:
            total += float(match.group(1))
            counted += 1
    existing = sum(
        1 for problem in REFERENCES for _ in (run_dir / "raw" / problem / group).glob("batch_*.npz")
    )
    if counted and counted == existing:
        return total
    return cached_value if cached_value is not None else (total if counted else None)


def _budget(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "budget.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def _gpu_info() -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    name = "unknown"
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "name": name,
        "count": 1,
        "logical_index": 0,
        "physical_index": visible.strip() or "unset",
        "selection_env": "CUDA_VISIBLE_DEVICES",
    }


def _skipped_groups(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "skipped_groups.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    entries = payload.get("skipped", [])
    return [entry for entry in entries if isinstance(entry, dict)]


def _divergence_reports(run_dir: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("diverged_*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        reports.extend(payload.get("diverged", []))
    return reports


def finalize(run_dir: Path, *, reason: str = "run finished for all complete groups") -> dict[str, Any]:
    g_payload = json.loads((run_dir / "g.json").read_text())
    cached_timing = run_dir / "timing_cacheds.json"
    legacy_timing = run_dir / "timing.json"
    timing_path = cached_timing if cached_timing.exists() else legacy_timing
    timing_payload = json.loads(timing_path.read_text())
    legacy_payload = (
        json.loads(legacy_timing.read_text()) if cached_timing.exists() and legacy_timing.exists() else None
    )
    budget = _budget(run_dir)
    start_epoch = budget.get("start_epoch")
    card_hours = (time.time() - float(start_epoch)) / 3600 if start_epoch else None

    raw_root = run_dir / "raw"
    problems: dict[str, Any] = {}
    not_run: list[dict[str, str]] = []
    skipped = {entry.get("group"): entry for entry in _skipped_groups(run_dir)}
    divergence = _divergence_reports(run_dir)

    def round_declaration(problem: str) -> dict[str, int]:
        """Rounds each group is entitled to under the frozen allocation rule."""
        item = timing_payload["timing"][problem]
        if "eas_rounds_cached_S" in item:
            return {
                "S": 200,
                "E1": eas_rounds_for(item, "E1"),
                "E2": eas_rounds_for(item, "E2"),
            }
        return {"S": 200, **{k: int(v) for k, v in item["eas_rounds"].items()}}

    for group, entry in skipped.items():
        not_run.append(
            {
                "group": group,
                "problem": "all",
                "reason": str(entry.get("reason", "group skipped")),
            }
        )
    for problem in REFERENCES:
        entry: dict[str, Any] = {"G": g_payload["problems"][problem]}
        timing = timing_payload["timing"][problem]
        entry["timing"] = timing
        if legacy_payload is not None:
            entry["timing_recache_S"] = legacy_payload["timing"][problem]
        entry["EAS"] = {}
        for group in ("S", "E1", "E2"):
            if group in skipped:
                continue
            total_rounds = round_declaration(problem)[group]
            if total_rounds < 1:
                not_run.append(
                    {
                        "problem": problem,
                        "group": group,
                        "reason": "no round budget allocated for this group",
                    }
                )
                continue
            # Cached S lives in its own folder so the earlier re-encoding run
            # stays auditable next to it.
            folder = "S_cached" if group == "S" else group
            trajectory, detail = _load_group(raw_root, problem, folder, round_limit=total_rounds)
            if trajectory is None:
                not_run.append({"problem": problem, "group": group, "reason": f"{folder}: {detail}"})
                continue
            try:
                curve = curve_at_fractions(
                    trajectory,
                    total_rounds=total_rounds,
                    reference_cost=REFERENCES[problem]["reference_cost"],
                )
            except ValueError as exc:
                not_run.append(
                    {
                        "problem": problem,
                        "group": group,
                        "reason": f"stale raw rounds vs timing.json: {exc}",
                    }
                )
                continue
            # Copy the terminal point before attaching the full curve: the
            # curve's "1.00" key is the very same dict and would self-reference.
            entry[group] = copy.deepcopy(curve["1.00"])
            entry[group]["curve"] = curve
            entry[group]["rounds"] = total_rounds
            entry[group]["encoding"] = "once_per_batch" if group == "S" else "not_applicable"
            if group in {"E1", "E2"}:
                entry["EAS"][group] = curve["1.00"]

        legacy_traj, legacy_detail = _load_group(raw_root, problem, "S")
        if legacy_traj is None:
            entry["S_recache"] = {"available": False, "reason": legacy_detail}
        else:
            try:
                legacy_curve = curve_at_fractions(
                    legacy_traj,
                    total_rounds=200,
                    reference_cost=REFERENCES[problem]["reference_cost"],
                )
            except ValueError as exc:
                entry["S_recache"] = {"available": False, "reason": str(exc)}
            else:
                entry["S_recache"] = copy.deepcopy(legacy_curve["1.00"])
                entry["S_recache"]["curve"] = legacy_curve
                entry["S_recache"]["rounds"] = 200
                entry["S_recache"]["encoding"] = "every_round"
                entry["S_recache"]["label"] = (
                    "S with the encoder re-run on every round (earlier implementation)"
                )
        problems[problem] = entry

    group_seconds = {group: _group_seconds(run_dir, group) for group in ("S", "E1", "E2")}

    # Quantify what the implementation change itself did to S, independent of
    # any timing argument: identical rounds and seeds, different caching.
    s_cache_effect: dict[str, Any] = {}
    for problem in REFERENCES:
        cached_s = problems[problem].get("S")
        recache_s = problems[problem].get("S_recache")
        if (
            isinstance(cached_s, dict)
            and "gap_percent" in cached_s
            and isinstance(recache_s, dict)
            and "gap_percent" in recache_s
        ):
            s_cache_effect[problem] = {
                "S_cached_gap_percent": cached_s["gap_percent"],
                "S_recache_gap_percent": recache_s["gap_percent"],
                "cached_minus_recache_pp": cached_s["gap_percent"] - recache_s["gap_percent"],
            }

    gates = {
        "code_commit": _git_commit(),
        "upstream_commit": "a259579cd1cb34c786942defd24a36004aa301a6",
        "gpu": _gpu_info(),
        "batch_size": SEARCH_BATCH_SIZE,
        "g_batch_size": G_BATCH_SIZE,
        "seed": 0,
        "total_single_card_hours": card_hours,
        "total_single_card_hours_scope": (
            "wall clock from the frozen budget start to finalization; includes idle gaps"
            if card_hours is not None
            else "budget.json missing"
        ),
        "group_seconds": group_seconds,
        "problems": problems,
        "reproduction": g_payload["reproduction"],
        "reproduction_by_problem": {
            problem: g_payload["problems"][problem]["reproduction"] for problem in REFERENCES
        },
        "judgment": decide(problems),
        "s_implementation_effect": s_cache_effect,
        "timing": timing_payload["timing"],
        "errors": [reason] + [str(entry.get("reason", "")) for entry in skipped.values()],
        "divergence": divergence,
        "not_run": not_run,
        "eas_bridge_changes": [
            "Instantiated RL4CO EASEmb and EASLay with default lambda and Adam settings.",
            "Adapted RRNet's (row, column) encoder tuple and PrecomputedCache layout.",
            "Applied RADAR dihedral8 augmentation before environment reset.",
            "Inserted the official EASLayerNet residual before RRNet pointer FFN and logits.",
            "Restored the original policy and pointer forward after every batch.",
            "Encoding is done once per batch and amortized across EAS iterations.",
        ],
        "other_gpu_load": (
            "Shared machine. GPU0 was occupied by an unrelated VLLM::EngineCore holding about "
            "243 GB for the whole run, so S was moved there only briefly and E1 stayed on GPU1. "
            "GPU1 also ran other users' vLLM batch scripts (s31_select, s30_detection, s32_g) at "
            "various times, which roughly doubled E1's per-batch wall time. Per-round timings were "
            "taken before the heavy contention, and fairness rests on the compute-matched round "
            "budgets rather than wall-clock equality."
        ),
        "changes": [
            "Pinned torch 2.7.0+cu128, rl4co 0.6.0, torchrl 0.8.0, tensordict 0.8.1.",
            "Upgraded Lightning to 2.6.6 to load the released checkpoints.",
            f"Search batch {SEARCH_BATCH_SIZE} with {EXPECTED_BATCHES} batches per problem; "
            f"G keeps batch {G_BATCH_SIZE}.",
            "S now encodes each batch once and re-decodes only, matching EAS. Its per-round time "
            "therefore excludes that one-off encoding, which is charged to the round budget.",
            "The earlier S implementation (encoder re-run every round) is kept as `S_recache`.",
            "Per-round reference cycles are collected explicitly; without that the allocator grew "
            "about 3 GiB per round until the card filled.",
            "E2 (EAS-Lay) is not_run: its adapted layer diverged to non-finite logits near the end of "
            "the allocated budget on both attempted ATSP batches, in bf16 and in fp32.",
            "Only groups complete over all 1,280 instances enter the comparison, and the judgment "
            "uses the encoding-amortized S.",
        ],
    }
    write_gates(run_dir / "gates.json", gates)
    write_result(run_dir / "RESULT.md", gates)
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
