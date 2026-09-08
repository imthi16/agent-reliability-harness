"""End-to-end: metrics.json is recomputable from raw episodes alone.

This is the hard rule from CLAUDE.md — CI must be able to regenerate every
reported number from committed fixtures with no provider access.
"""

import json

import pytest

from arh.agent.replay import ReplayModel
from arh.metrics.aggregate import compute_metrics, metrics_from, write_metrics
from arh.runner.episode import run_episode
from arh.runner.record import EpisodeWriter, read_records
from arh.tasks import load_suite


@pytest.fixture(scope="module")
def suite():
    return {t.task_id: t for t in load_suite()}


def _fixture_episodes(suite, task_ids, k_runs=4):
    """Real episodes from the scripted agent: every 4th run drops its last action."""
    out = []
    for task_id in task_ids:
        task = suite[task_id]
        for k in range(k_runs):
            script = task.solution[:-1] if k == 3 else task.solution
            out.append(run_episode(task, ReplayModel(script, confidence=90 if k != 3 else 20),
                                   k_index=k, temperature=0.7))
    return out


def test_metrics_recompute_from_disk(tmp_path, suite):
    records = _fixture_episodes(suite, ["pipeline-b05-t1", "files-b05-t1"])
    writer = EpisodeWriter(tmp_path / "raw" / "episodes.jsonl")
    for r in records:
        writer.append(r)

    metrics = metrics_from(tmp_path / "raw", tmp_path / "metrics.json")

    reloaded = json.loads((tmp_path / "metrics.json").read_text())
    assert reloaded["n_episodes"] == 8
    # 3 of 4 runs pass per task -> pass^1 = 0.75, pass^4 = 0
    assert metrics["pass_k"]["1"] == pytest.approx(0.75)
    assert metrics["pass_k"]["4"] == pytest.approx(0.0)
    assert metrics["headline"]["delta_points"] == pytest.approx(75.0)


def test_tier1_fields_are_populated(tmp_path, suite):
    records = _fixture_episodes(suite, ["pipeline-b05-t1", "pipeline-b10-t1",
                                        "pipeline-b20-t1"])
    metrics = write_metrics(records, tmp_path / "metrics.json")

    assert metrics["pass_k"], "pass^k curve must exist"
    assert metrics["horizon"]["fit"]["p_hat"] is not None
    assert metrics["dimensions"]["R_Con"] is not None
    assert metrics["dimensions"]["R_Pred"] is not None
    assert metrics["R"] is not None


def test_missing_dimensions_are_null_with_a_stated_reason(tmp_path, suite):
    """No perturbation arms were run, so R_Rob must be null and say why."""
    metrics = write_metrics(_fixture_episodes(suite, ["files-b05-t1"]),
                            tmp_path / "metrics.json")
    assert metrics["dimensions"]["R_Rob"] is None
    assert any("R_Rob" in reason for reason in metrics["incomplete"])


def test_perturbed_episodes_do_not_contaminate_the_baseline_profile(tmp_path, suite):
    """pass^k describes the unperturbed agent; perturbed arms only feed R_Rob."""
    task = suite["files-b05-t1"]
    baseline = [run_episode(task, ReplayModel(task.solution), k_index=k) for k in range(4)]
    perturbed = [run_episode(task, ReplayModel(task.solution[:-1]), k_index=k,
                             perturbation="prompt", wording_index=1) for k in range(4)]

    metrics = compute_metrics(baseline + perturbed)
    assert metrics["pass_k"]["1"] == pytest.approx(1.0), "baseline is unaffected"
    assert metrics["robustness"]["R_prompt"] == pytest.approx(0.0)
    assert metrics["n_baseline_episodes"] == 4


def test_temperatures_do_not_pool_into_one_profile(suite):
    """T0 and T7 are different populations, exactly like control vs intervention.

    `PLANS["full"]` runs both, so before the split a full campaign averaged two
    sampling conditions into one pass^k / C_out / P_brier -- a number belonging
    to neither condition, with no error and nothing in the output saying so.
    """
    task = suite["files-b05-t1"]
    warm = [run_episode(task, ReplayModel(task.solution), k_index=k, temperature=0.7)
            for k in range(4)]
    # Every T0 run fails, so pooling would be visible as a halved pass^1.
    cold = [run_episode(task, ReplayModel(task.solution[:-1]), k_index=k, temperature=0.0)
            for k in range(4)]

    metrics = compute_metrics(warm + cold)

    assert metrics["profile_temperature"] == 0.7
    assert metrics["n_baseline_episodes"] == 4, "only the canonical condition is scored"
    assert metrics["pass_k"]["1"] == pytest.approx(1.0), "T0 failures must not leak in"
    assert metrics["conditions"]["baseline_temperatures"] == [0.0, 0.7]


def test_sampling_regimes_report_both_conditions_paired(suite):
    task = suite["files-b05-t1"]
    warm = [run_episode(task, ReplayModel(task.solution), k_index=k, temperature=0.7)
            for k in range(4)]
    cold = [run_episode(task, ReplayModel(task.solution[:-1]), k_index=k, temperature=0.0)
            for k in range(4)]

    regimes = compute_metrics(warm + cold)["sampling_regimes"]

    assert set(regimes["by_temperature"]) == {"0.0", "0.7"}
    assert regimes["by_temperature"]["0.7"]["accuracy"] == pytest.approx(1.0)
    assert regimes["by_temperature"]["0.0"]["accuracy"] == pytest.approx(0.0)
    assert regimes["n_cells_paired"] == 4
    # Signed low -> high, so a negative number always reads as "sampling costs this".
    assert regimes["delta"]["from_temperature"] == 0.0
    assert regimes["delta"]["to_temperature"] == 0.7
    assert regimes["delta"]["accuracy_points"] == pytest.approx(100.0)


def test_one_temperature_is_not_reported_as_a_comparison(suite):
    """The 288 collected episodes are all T=0.7; that is not a T0-vs-T7 result."""
    task = suite["files-b05-t1"]
    records = [run_episode(task, ReplayModel(task.solution), k_index=k, temperature=0.7)
               for k in range(4)]
    metrics = compute_metrics(records)
    assert metrics["sampling_regimes"] is None
    assert metrics["profile_temperature"] == 0.7


def test_profile_falls_back_when_the_canonical_temperature_is_absent(suite):
    """A T0-only study still gets a profile, and it says which condition it is."""
    task = suite["files-b05-t1"]
    records = [run_episode(task, ReplayModel(task.solution), k_index=k, temperature=0.0)
               for k in range(4)]
    metrics = compute_metrics(records)
    assert metrics["profile_temperature"] == 0.0
    assert metrics["n_baseline_episodes"] == 4


def test_metrics_are_deterministic(tmp_path, suite):
    records = _fixture_episodes(suite, ["orders-b05-t1"])
    a = compute_metrics(records)
    b = compute_metrics(records)
    for key in ("pass_k", "consistency", "predictability", "R"):
        assert a[key] == b[key]


def test_empty_input_is_reported_not_crashed():
    assert compute_metrics([])["n_episodes"] == 0
