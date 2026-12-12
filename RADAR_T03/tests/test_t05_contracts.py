from __future__ import annotations

import json

import numpy as np
import pytest

from radar_t03.t05 import paired_bootstrap, run_t05b


def test_paired_bootstrap_reports_improvement_interval() -> None:
    baseline = np.full(64, 10.0)
    variant = np.full(64, 9.5)
    result = paired_bootstrap(baseline, variant, repeats=200, seed=7)
    assert result["mean_absolute_difference"] == -0.5
    assert result["mean_relative_difference_percent"] == pytest.approx(-5.0)
    assert result["absolute_difference_ci95"][1] < 0
    assert result["relative_difference_ci95_percent"][1] < 0


def test_t05b_marks_significant_lower_cost_as_paper_ready(tmp_path) -> None:
    task = tmp_path / "ood" / "atsp_new_cities"
    for group, value in (("G", 10.0), ("E1", 9.8)):
        path = task / "raw" / group / "batch_000.npz"
        path.parent.mkdir(parents=True)
        np.savez_compressed(path, costs=np.full(32, value, dtype=np.float32))

    payload = run_t05b(t04_ood_root=tmp_path / "ood", output=tmp_path / "out")
    result = payload["tasks"]["atsp_new_cities"]
    assert result["status"] == "paper_ready"
    assert result["instances"] == 32
    saved = json.loads((tmp_path / "out" / "t05b_results.json").read_text())
    assert saved["tasks"]["atsp_new_cities"]["status"] == "paper_ready"
