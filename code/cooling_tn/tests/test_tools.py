"""Regression tests of the analysis helpers (cooling_tn.analysis) and of the run files (cooling_tn.runs)."""

import json

import numpy as np
import pytest
from cooling_tn import analysis, runs


def test_first_index_below_and_first_passage():
    assert analysis.first_index_below(np.array([3.0, 2.0, 0.5, 0.1]), 1.0) == 2
    assert analysis.first_index_below(np.array([3.0, 2.0]), 1.0) is None
    E = np.array([[3.0, 0.5, 0.1], [3.0, 2.0, 2.0], [0.2, 0.1, 0.0]])
    fp = analysis.first_passage_times(E, 1.0)
    assert fp[0] == 1 and np.isnan(fp[1]) and fp[2] == 0


def test_crossing_resamples_full_sample_without_noise():
    # identical rows: every resample has the same mean, so the crossing is exact
    E = np.tile(np.array([4.0, 2.0, 1.0, 0.5]), (10, 1))
    out = analysis.crossing_resamples(E, 0.8, 10, 50, np.random.default_rng(1))
    assert np.all(out == 3)
    never = analysis.crossing_resamples(E, 0.1, 10, 5, np.random.default_rng(1))
    assert np.all(np.isnan(never))


def test_runs_roundtrip_and_no_overwrite(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "params.json").write_text(json.dumps({"config": {"run_name": "run"}, "task_ids": ["a", "b"]}))
    runs.save_task(run_dir, {"task_id": "b", "N": 4}, {"x": np.arange(3)})
    runs.save_task(run_dir, {"task_id": "a", "N": 6}, {"x": np.ones(2)})
    params, tasks = runs.load_run(run_dir)
    assert [t["task_id"] for t, _ in tasks] == ["a", "b"] and tasks[1][0]["N"] == 4
    np.testing.assert_array_equal(tasks[1][1]["x"], np.arange(3))
    runs.require_complete(params, tasks)
    with pytest.raises(FileExistsError):
        runs.save_task(run_dir, {"task_id": "a"}, {"x": np.zeros(1)})
    with pytest.raises(FileNotFoundError):
        runs.load_run(tmp_path / "missing")
    params["task_ids"].append("c")
    with pytest.raises(RuntimeError):
        runs.require_complete(params, tasks)


def test_crossing_error_scaling_of_independent_exponentials():
    # rows: indicator of "still excited" with exponential waiting times (mean tau); the mean crosses c at about
    # tau ln(1/c) and the relative error of the crossing falls as M^-1/2
    rng = np.random.default_rng(7)
    tau, n = 50.0, 600
    T = rng.exponential(tau, 4000)
    E = (np.arange(n + 1)[None, :] < T[:, None]).astype(float)
    s = analysis.crossing_error_scaling(E, 0.1, (50, 200, 800, 3200), 200, rng)
    assert abs(s["n_c"] - tau * np.log(10)) < 0.1 * tau * np.log(10)
    assert np.all(np.diff(s["rel"]) < 0) and 200 < s["M5"] < 3200
    # estimate of notebook 04a: rel = sqrt((1 - c) / (c M)) for an exponential tail with t_c = tau ln(1/c), here within 30 %
    M5_estimate = (1 - 0.1) / 0.1 / (0.05 * np.log(10)) ** 2
    assert abs(s["M5"] / M5_estimate - 1) < 0.3
    assert s["fp_frac"] == 1.0 and abs(s["fp_cv"] - 1.0) < 0.1  # exponential waiting times: coefficient of variation 1
