from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from radar_t03.aggregate import (
    checkpoint_rounds,
    curve_at_fractions,
    decide,
    eas_round_allocation,
    gap_percent,
    write_result,
)


def test_gap_and_checkpoint_rounds() -> None:
    assert gap_percent(40.0, 38.0) == (40.0 / 38.0 - 1.0) * 100.0
    assert checkpoint_rounds(200) == {"0.05": 10, "0.10": 20, "0.25": 50, "0.50": 100, "1.00": 200}
    trajectory = np.stack([np.linspace(50, 40, 200), np.linspace(52, 42, 200)])
    curve = curve_at_fractions(trajectory, total_rounds=200, reference_cost=38.0)
    assert curve["1.00"]["mean_cost"] == 41.0


def test_decision_rules() -> None:
    results = {
        "atsp": {
            "G": {"gap_percent": 10.0},
            "S": {"gap_percent": 9.0},
            "EAS": {"E1": {"gap_percent": 5.0}},
        },
        "rcvrp": {
            "G": {"gap_percent": 8.0},
            "S": {"gap_percent": 7.5},
            "EAS": {"E2": {"gap_percent": 4.0}},
        },
        "rcvrptw": {
            "G": {"gap_percent": 9.0},
            "S": {"gap_percent": 8.0},
            "EAS": {"E1": {"gap_percent": 8.5}},
        },
    }
    judgment = decide(results)
    assert judgment["overall"] == "promising"
    assert judgment["eas_better_than_S"]["atsp"] is True


def test_search_not_better() -> None:
    results = {
        problem: {
            "G": {"gap_percent": 10.0},
            "S": {"gap_percent": 5.0},
            "EAS": {"E1": {"gap_percent": 6.0}},
        }
        for problem in ("atsp", "rcvrp", "rcvrptw")
    }
    assert decide(results)["overall"] == "search_not_better"


def test_eas_allocation_charges_encoding_once() -> None:
    # EAS is 2x cheaper per iteration but pays a 50 s encoding bill.
    allocation = eas_round_allocation(
        {"S": 5.0, "E1": 2.5, "E2": 10.0},
        {"E1": 50.0, "E2": 0.0},
        base_rounds=200,
    )
    assert allocation["budget_seconds"] == 1000.0
    assert allocation["r1"] == 0.5
    assert allocation["eas_rounds"]["E1"] == 380
    assert allocation["eas_rounds"]["E2"] == 100


def test_eas_allocation_handles_missing_sampling() -> None:
    allocation = eas_round_allocation({"E1": 1.0}, {"E1": 1.0}, base_rounds=200)
    assert allocation["eas_rounds"] == {"E1": 0, "E2": 0}
    assert allocation["r1"] is None and allocation["r2"] is None


def _sample_curve() -> dict:
    return curve_at_fractions(
        np.stack([np.linspace(50, 40, 200)]),
        total_rounds=200,
        reference_cost=38.0,
    )


def test_aliasing_curve_terminal_point_is_circular() -> None:
    # Old code assigned curve["1.00"] itself and then attached the curve to it,
    # so the dict became its own ancestor.
    curve = _sample_curve()
    aliased = {"curve": curve}
    aliased["curve"]["1.00"] = aliased
    with pytest.raises(ValueError, match="Circular reference"):
        json.dumps(aliased)


def test_curve_attachment_is_json_serializable(tmp_path) -> None:
    curve = _sample_curve()
    terminal = copy.deepcopy(curve["1.00"])
    terminal["curve"] = curve
    gates = {
        "judgment": {"overall": "unclear", "gap_reduction": {}, "eas_better_than_S": {}},
        "reproduction": "pass",
        "batch_size": 48,
        "g_batch_size": 32,
        "total_single_card_hours": 1.0,
        "total_single_card_hours_scope": "test",
        "problems": {
            "atsp": {
                "G": {"gap_percent": 0.75},
                "S": terminal,
                "E1": terminal,
                "E2": terminal,
            }
        },
        "timing": {},
        "eas_bridge_changes": [],
        "changes": ["x"],
        "other_gpu_load": "unknown",
    }
    json.dumps(gates, sort_keys=True)
    write_result(tmp_path / "RESULT.md", gates)
    assert "atsp" in (tmp_path / "RESULT.md").read_text()
