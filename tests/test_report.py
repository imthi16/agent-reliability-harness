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


def test_false_positive_figure_needs_both_panels(metrics, tmp_path):
    """The figure's whole claim is the pass^k drop *next to* the flat s(B).

    One panel alone is either an unrefuted collapse or a bare horizon curve, so a
    partial spec_regimes block must render nothing rather than half an argument.
    """
    assert "spec_regimes" not in metrics or not metrics.get("spec_regimes")
    assert plots.false_positive(metrics, tmp_path / "fp.png") is None

    pass_k_only = {"spec_regimes": {"goal_only": {"pass_k": {"1": 0.98, "2": 0.92}}}}
    assert plots.false_positive(pass_k_only, tmp_path / "fp.png") is None
    assert not (tmp_path / "fp.png").exists()


def test_false_positive_figure_renders_from_both_series(tmp_path):
    metrics = {
        "n_baseline_episodes": 48,
        "conditions": {"agent_models": ["gemini-3.1-flash-lite"]},
        "spec_regimes": {
            "enumerated": {"pass_k": {"1": 1.0, "2": 1.0, "3": 1.0, "4": 1.0}},
            "goal_only": {
                "pass_k": {"1": 0.979, "2": 0.958, "3": 0.938, "4": 0.917},
                "s_by_bucket": {"5": 0.917, "10": 1.0, "20": 1.0, "40": 1.0},
                "p_hat": 0.9998, "h50": 3386,
            },
        },
    }
    out = plots.false_positive(metrics, tmp_path / "fp.png")
    assert out is not None and out.exists() and out.stat().st_size > 0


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
        "pass_k_curve": None, "horizon_decay": None, "spec_regime_horizon": None,
        "false_positive": None, "metric_profile": None, "intervention_delta": None,
    }


# ------------------------------------------------- README injection (no drift)


def test_inject_replaces_only_the_marked_block():
    doc = (f"# Title\n\nprose above\n\n{tables.BEGIN_MARKER}\nstale numbers\n"
           f"{tables.END_MARKER}\n\nprose below\n")
    out = tables.inject("## Headline\n\n- fresh\n", doc)

    assert "stale numbers" not in out
    assert "- fresh" in out
    assert "prose above" in out and "prose below" in out
    assert out.count(tables.BEGIN_MARKER) == 1
    assert out.count(tables.END_MARKER) == 1


def test_inject_is_idempotent():
    """The daily cron injects every sitting; repeated runs must not accumulate."""
    doc = f"# T\n\n{tables.BEGIN_MARKER}\n{tables.END_MARKER}\n\ntail\n"
    once = tables.inject("body\n", doc)
    twice = tables.inject("body\n", once)
    assert once == twice


def test_inject_refuses_a_document_without_markers():
    """Appending to an unprepared file is how a doc ends up with two
    contradictory headline sections."""
    with pytest.raises(tables.MarkersMissing):
        tables.inject("body", "# Title\n\nno markers here\n")
    with pytest.raises(tables.MarkersMissing):
        tables.inject("body", f"{tables.END_MARKER}\n{tables.BEGIN_MARKER}\n")  # inverted


def test_inject_into_file_reports_whether_bytes_changed(metrics, tmp_path):
    path = tmp_path / "DOC.md"
    path.write_text(f"# D\n\n{tables.BEGIN_MARKER}\n{tables.END_MARKER}\n")

    assert tables.inject_into_file(metrics, path) is True
    assert tables.inject_into_file(metrics, path) is False, "second write is a no-op"
    assert "## Reliability metric profile" in path.read_text()


def test_readme_keeps_its_generated_block():
    """The README's numbers must stay generated. Deleting the markers would send
    it back to hand-typed values that drift from metrics.json on the next sitting.
    """
    from pathlib import Path

    readme = Path(__file__).resolve().parent.parent / "README.md"
    text = readme.read_text()
    assert tables.BEGIN_MARKER in text and tables.END_MARKER in text
    assert text.index(tables.BEGIN_MARKER) < text.index(tables.END_MARKER)


def test_injected_block_omits_the_wall_clock(metrics, tmp_path):
    """A scheduled sitting that collects nothing must not rewrite the README.

    metrics.json gets a fresh `generated_at` on every recompute, so leaving the
    timestamp in the injected block would churn a committed document daily and
    make "did the numbers change?" unanswerable from git.
    """
    path = tmp_path / "DOC.md"
    path.write_text(f"# D\n\n{tables.BEGIN_MARKER}\n{tables.END_MARKER}\n")
    assert tables.inject_into_file(metrics, path) is True

    recomputed = dict(metrics, generated_at="2099-01-01T00:00:00+00:00")
    assert tables.inject_into_file(recomputed, path) is False, \
        "only a timestamp changed; the document must not be rewritten"

    body = path.read_text()
    assert "2099-01-01" not in body
    assert metrics["git_sha"] in body, "provenance still needs the commit"


# --------------------------------------------- intervention attribution guards


def _arm_pair(*, gain, rollbacks, tokens_after=200):
    """Two synthetic arms with controllable gain and rollback count."""
    from arh.metrics.aggregate import compare_arms
    from arh.runner.record import EpisodeRecord

    def rec(k, success, intervention, **kw):
        return EpisodeRecord(
            episode_id=f"t1|k{k}|{'iv' if intervention else 'base'}", task_id="t1",
            domain="pipeline", bucket=5, variant=1, seed=1, k_index=k, temperature=0.7,
            success=success, intervention=intervention, input_tokens=100,
            # n_actions must be realistic: rollbacks with zero actions is itself
            # incoherent and (correctly) trips one of the guards under test.
            output_tokens=0, n_actions=5, **kw)

    control = [rec(k, k < 2, False) for k in range(4)]
    treated = [rec(k, k < (2 + gain), True, n_rollbacks=rollbacks) for k in range(4)]
    for t in treated:
        t.input_tokens = tokens_after
    return compare_arms(control + treated)


def test_gain_with_zero_rollbacks_is_flagged():
    """The guard that matters most: with zero interventions the arms differ for some
    reason *other* than the intervention — a wiring slip, or a verifier that never
    fired — and any delta is noise presented as an effect."""
    c = _arm_pair(gain=2, rollbacks=0)
    assert c["delta"]["accuracy_points"] > 0
    assert any("never rolled back" in w for w in c["warnings"])


def test_no_warning_when_the_gain_came_with_rollbacks():
    c = _arm_pair(gain=2, rollbacks=3, tokens_after=250)
    assert c["delta"]["accuracy_points"] > 0
    assert not any("never rolled back" in w for w in c["warnings"])


def test_rollbacks_that_cost_nothing_are_flagged():
    """Retries have to show up in the token bill; if they do not, the accounting
    that produced the cost multiple is wrong.

    Both arms run the same number of actions here, so there is no shorter-episode
    explanation available and the accounting really is the suspect.
    """
    c = _arm_pair(gain=1, rollbacks=3, tokens_after=100)   # identical tokens
    assert c["delta"]["cost_multiple_tokens"] == pytest.approx(1.0)
    assert any("no more tokens" in w for w in c["warnings"])


def test_a_cheaper_treated_arm_that_merely_died_early_is_not_called_cheaper():
    """The confound this guard exists for, measured live on 2026-08-01.

    14 of 48 treated episodes ended at `verifier_exhausted` around step 2, so the
    treated mean fell to 0.63x the control's tokens and the pre-registered
    intervention read as a third *cheaper* than doing nothing. It is not cheaper;
    it is quitting sooner. Over the cells both arms actually completed it costs
    0.99x — same denominator, opposite conclusion — so the like-for-like ratio is
    reported beside the headline one and the warning names the real cause.
    """
    from arh.metrics.aggregate import compare_arms
    from arh.runner.record import EpisodeRecord

    def rec(k, *, success, intervention, actions, tokens, **kw):
        return EpisodeRecord(
            episode_id=f"t1|k{k}|{'iv' if intervention else 'base'}", task_id="t1",
            domain="pipeline", bucket=5, variant=1, seed=1, k_index=k, temperature=0.7,
            success=success, intervention=intervention, input_tokens=tokens,
            output_tokens=0, n_actions=actions, **kw)

    # Control completes all four. Treated wins two at parity and quits early on two.
    control = [rec(k, success=True, intervention=False, actions=20, tokens=1000)
               for k in range(4)]
    treated = [rec(0, success=True, intervention=True, actions=20, tokens=1000,
                   n_rollbacks=1),
               rec(1, success=True, intervention=True, actions=20, tokens=1000,
                   n_rollbacks=1),
               rec(2, success=False, intervention=True, actions=2, tokens=100,
                   n_rollbacks=2, failure_mode="verifier_exhausted"),
               rec(3, success=False, intervention=True, actions=2, tokens=100,
                   n_rollbacks=2, failure_mode="verifier_exhausted")]

    c = compare_arms(control + treated)
    delta = c["delta"]

    # The naive ratio says "cheaper"...
    assert delta["cost_multiple_tokens"] < 1.0
    # ...while the like-for-like ratio over completed cells says "the same".
    assert delta["n_cells_completed_by_both"] == 2
    assert delta["cost_multiple_tokens_completed"] == pytest.approx(1.0)

    # And the warning must attribute it to shorter episodes, not to bad accounting.
    warning = next(w for w in c["warnings"] if "0.55x" in w or "ended sooner" in w)
    assert "ended sooner" in warning
    assert "no more tokens" not in warning


def test_warnings_reach_the_markdown_table():
    c = _arm_pair(gain=2, rollbacks=0)
    text = tables.intervention_table({"intervention": c})
    assert "⚠️" in text and "never rolled back" in text


def test_a_clean_comparison_carries_no_warnings():
    c = _arm_pair(gain=0, rollbacks=2, tokens_after=250)
    assert c["warnings"] == []
