"""Phase 6 gate: the report never invents a number.

The risk this file guards is specific. Reporting code is where a null quietly
becomes a zero, a preliminary sample loses its size, and a figure gets written
whether or not there is anything in it — and every one of those reads as a result.
So the tests are mostly about absence: what must NOT be drawn, and what must stay
visibly null.
"""

import json

import pytest

from arh.agent.replay import ReplayModel
from arh.metrics.aggregate import compute_metrics
from arh.report import plots, tables
from arh.runner.episode import run_episode
from arh.tasks import load_suite


@pytest.fixture(scope="module")
def suite():
    return {t.task_id: t for t in load_suite()}


@pytest.fixture(scope="module")
def metrics(suite):
    """Real episodes from the scripted agent: every 4th run drops its last action."""
    records = []
    for task_id in ("pipeline-b05-t1", "pipeline-b10-t1", "files-b05-t1"):
        task = suite[task_id]
        for k in range(4):
            script = task.solution[:-1] if k == 3 else task.solution
            records.append(run_episode(task, ReplayModel(script, confidence=90 if k != 3 else 30),
                                       k_index=k, temperature=0.7))
    return compute_metrics(records)


@pytest.fixture(scope="module")
def metrics_with_intervention(suite):
    records = []
    task = suite["pipeline-b05-t1"]
    for k in range(4):
        for iv in (False, True):
            script = task.solution[:-1] if (k == 3 and not iv) else task.solution
            records.append(run_episode(task, ReplayModel(script), k_index=k, intervention=iv))
    return compute_metrics(records)


# ------------------------------------------------------------------- figures


def test_every_supported_figure_is_written(metrics, tmp_path):
    figures = plots.render_all(metrics, tmp_path)
    for name in ("pass_k_curve", "horizon_decay", "metric_profile"):
        assert figures[name] is not None, f"{name} should render from these episodes"
        assert figures[name].exists() and figures[name].stat().st_size > 0


def test_no_figure_is_written_without_data(tmp_path):
    """A figure that exists must be backed by episodes — no empty axes waiting."""
    figures = plots.render_all({"n_episodes": 0}, tmp_path)
    assert all(path is None for path in figures.values())
    assert list(tmp_path.iterdir()) == []


def test_intervention_figure_is_skipped_until_the_arm_runs(metrics, tmp_path):
    assert metrics["intervention"] is None
    assert plots.intervention_delta(None, tmp_path / "x.png") is None
    assert not (tmp_path / "x.png").exists()


def test_intervention_figure_renders_once_both_arms_exist(metrics_with_intervention, tmp_path):
    out = plots.intervention_delta(metrics_with_intervention["intervention"], tmp_path / "iv.png")
    assert out is not None and out.exists()


def test_profile_figure_renders_when_only_some_slots_are_null(metrics, tmp_path):
    """R_Rob is null here; the figure must still render and label it, not skip."""
    assert metrics["dimensions"]["R_Rob"] is None
    assert plots.metric_profile(metrics, tmp_path / "p.png") is not None


def test_bucket_ramp_is_ordinal_not_categorical():
    """Buckets are ordered (5 < 10 < 20 < 40), so the colour must carry the order.

    A categorical palette here would imply the buckets are unordered names. The
    ramp is one hue with monotonically decreasing lightness; this pins the shape,
    the CVD/lightness thresholds were checked with the palette validator.
    """
    assert len(plots.BUCKET_RAMP) == len(plots.SERIES) == 4
    brightness = [int(c[1:3], 16) + int(c[3:5], 16) + int(c[5:7], 16)
                  for c in plots.BUCKET_RAMP]
    assert brightness == sorted(brightness, reverse=True), "ramp must read light -> dark"
    assert len(set(plots.SERIES)) == 4, "categorical slots must be distinct"


# -------------------------------------------------------------------- tables


def test_null_renders_as_null_never_as_zero(metrics):
    """The reader must be able to tell 'measured and low' from 'not measured'."""
    assert tables.fmt(None) == "null"
    assert tables.fmt(0.0) == "0.000"

    profile = tables.profile_table(metrics)
    r_rob_row = next(line for line in profile.splitlines() if "`R_Rob`" in line)
    assert "null" in r_rob_row
    assert "0.000" not in r_rob_row


def test_profile_table_covers_all_twelve_slots(metrics):
    profile = tables.profile_table(metrics)
    for slot in ("C_out", "C_traj_d", "C_traj_s", "C_res", "C_conf", "P_brier", "P_cal",
                 "P_auroc", "R_prompt", "R_fault", "R_struct", "R_Con", "R_Pred", "R_Rob", "R"):
        assert f"`{slot}`" in profile, f"{slot} missing from the profile table"


def test_headline_carries_the_sample_size(metrics):
    headline = tables.headline_block(metrics)
    assert f"{metrics['n_baseline_episodes']} baseline episodes" in headline
    assert "gemini" in headline or "unknown" in headline


def test_headline_flags_a_negative_r_squared(metrics):
    """A worse-than-flat fit is a finding about the i.i.d. model, not a footnote."""
    r2 = metrics["horizon"]["fit"]["r_squared"]
    headline = tables.headline_block(metrics)
    if r2 is not None and r2 < 0:
        assert "worse than a horizontal line" in headline


def test_headline_refuses_a_degenerate_collapse_claim():
    """With K=1 there is no curve; 'pass^1 -> pass^1 (-0.0 pts)' would read as a
    measured null effect rather than an absent measurement."""
    degenerate = {
        "headline": {"pass_1": 0.9, "pass_k_max": 0.9, "k_max": 1, "delta_points": 0.0,
                     "p_hat": None, "h50": None},
        "n_baseline_episodes": 3, "n_episodes": 3, "R": None, "dimensions": {},
        "horizon": {"fit": {}}, "conditions": {"agent_models": ["m"]},
    }
    headline = tables.headline_block(degenerate)
    assert "no pass^k curve yet" in headline
    assert "-0.0 pts" not in headline


def test_pass_k_table_keeps_rows_the_overall_curve_does_not_reach():
    """Each bucket's K is independent of the overall K (the minimum across tasks).

    Driving the rows off the overall curve alone drops every per-bucket k above
    that minimum — which is exactly where the collapse shows up in a partially
    complete campaign.
    """
    partial = {
        "pass_k": {"1": 0.9},                                  # overall K = 1
        "pass_k_by_bucket": {"10": {"1": 0.75, "2": 0.5, "3": 0.25, "4": 0.0}},
    }
    table = tables.pass_k_table(partial)
    rows = [line for line in table.splitlines() if line.startswith("| ")][1:]  # drop header
    assert len(rows) == 4, "k = 1..4 must all appear"
    assert "0.000" in rows[-1], "the B=10 collapse to 0 must survive into the table"
    assert "null" in rows[-1], "the overall column has no k=4 value and must say null"


def test_intervention_table_says_so_when_the_arm_has_not_run(metrics):
    text = tables.intervention_table(metrics)
    assert "has not run" in text
    assert "EXPERIMENT.md" in text


def test_intervention_table_reports_the_paired_delta(metrics_with_intervention):
    text = tables.intervention_table(metrics_with_intervention)
    assert "rollbacks/episode" in text
    assert "Paired on" in text
    assert "Failure modes" in text


def test_full_report_is_markdown_and_names_its_provenance(metrics):
    report = tables.render_all(metrics)
    assert report.startswith("## Headline")
    for heading in ("## Reliability metric profile", "## pass^k curve",
                    "## Horizon decay", "## Intervention"):
        assert heading in report
    assert "arh metrics" in report, "the report must say how to recompute itself"
    assert report.endswith("\n")


def test_report_survives_a_metrics_file_with_every_slot_null(tmp_path):
    """`arh report` on a barely-populated metrics.json must not crash."""
    sparse = {"n_episodes": 1, "n_baseline_episodes": 1, "pass_k": {}, "horizon": {},
              "consistency": {}, "predictability": {}, "robustness": {},
              "dimensions": {"R_Con": None, "R_Pred": None, "R_Rob": None},
              "R": None, "intervention": None, "headline": {}, "conditions": {}}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(sparse))

    report = tables.render_from_file(path)
    assert "null" in report
    assert plots.render_from_file(path, tmp_path) == {
        "pass_k_curve": None, "horizon_decay": None,
        "metric_profile": None, "intervention_delta": None,
    }
