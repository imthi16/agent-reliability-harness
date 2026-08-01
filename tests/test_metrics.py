"""Every metric against hand-computed fixtures.

Expected values are worked out by hand from the formulas in CLAUDE.md, not
captured from this implementation's output — a snapshot test would happily pin
a wrong formula forever.
"""

import math

import pytest

from arh.metrics.consistency import (
    c_conf,
    c_out,
    c_out_task,
    c_res,
    c_traj_d,
    c_traj_s,
    js_distance,
    levenshtein,
    sequence_similarity,
)
from arh.metrics.horizon import fit_horizon, variance_by_bucket
from arh.metrics.pass_k import pass_hat_k, pass_k_curve
from arh.metrics.predictability import (
    auroc, brier_score, expected_calibration_error, predictability_profile,
)
from arh.metrics.robustness import robustness_profile, robustness_ratio
from arh.runner.record import EpisodeRecord


def rec(task_id="t1", *, k=0, success=True, bucket=5, confidence=None,
        perturbation="none", tools=None, **kw):
    return EpisodeRecord(
        episode_id=f"{task_id}|k{k}|{perturbation}", task_id=task_id, domain="pipeline",
        bucket=bucket, variant=1, seed=1, k_index=k, temperature=0.7,
        perturbation=perturbation, success=success, confidence=confidence,
        tool_sequence=tools or [], **kw,
    )


# ============================================================ pass^k


def test_pass_hat_k_hand_computed():
    # One task, K=4, c_t=3.  pass^1 = C(3,1)/C(4,1) = 3/4
    #                        pass^2 = C(3,2)/C(4,2) = 3/6  = 0.5
    #                        pass^3 = C(3,3)/C(4,3) = 1/4  = 0.25
    #                        pass^4 = 0 (c_t < k)
    runs = [[True, True, True, False]]
    assert pass_hat_k(runs, 1) == pytest.approx(0.75)
    assert pass_hat_k(runs, 2) == pytest.approx(0.5)
    assert pass_hat_k(runs, 3) == pytest.approx(0.25)
    assert pass_hat_k(runs, 4) == pytest.approx(0.0)


def test_pass_hat_k_averages_over_tasks():
    # task A: 4/4 -> pass^2 = C(4,2)/C(4,2) = 1
    # task B: 2/4 -> pass^2 = C(2,2)/C(4,2) = 1/6
    runs = [[True] * 4, [True, True, False, False]]
    assert pass_hat_k(runs, 2) == pytest.approx((1.0 + 1 / 6) / 2)


def test_pass_k_collapses_when_runs_disagree():
    """The phenomenon the repo exists to measure: high pass^1, low pass^K."""
    runs = [[True, True, True, False]] * 3
    assert pass_hat_k(runs, 1) == pytest.approx(0.75)
    assert pass_hat_k(runs, 4) == pytest.approx(0.0)


def test_task_with_too_few_runs_is_excluded_not_zeroed():
    runs = [[True, True, True, True], [True]]     # second task has K=1
    assert pass_hat_k(runs, 2) == pytest.approx(1.0)


def test_pass_k_curve_from_records():
    records = [rec("t1", k=i, success=s) for i, s in enumerate([True, True, True, False])]
    curve = pass_k_curve(records)
    assert curve == {1: pytest.approx(0.75), 2: pytest.approx(0.5),
                     3: pytest.approx(0.25), 4: pytest.approx(0.0)}


# ============================================================ horizon


def test_fit_recovers_a_known_p():
    # s(B) = 0.9^B exactly -> p_hat must come back as 0.9, R^2 == 1
    s = {5: 0.9 ** 5, 10: 0.9 ** 10, 20: 0.9 ** 20, 40: 0.9 ** 40}
    fit = fit_horizon(s)
    assert fit.p_hat == pytest.approx(0.9, abs=1e-12)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)
    # H50 = ln(0.5)/ln(0.9) = 6.5788...
    assert fit.h50 == pytest.approx(math.log(0.5) / math.log(0.9))


def test_floored_buckets_are_excluded_and_reported():
    fit = fit_horizon({5: 0.8, 10: 0.6, 20: 0.0, 40: 0.0})
    assert fit.excluded_buckets == [20, 40]
    assert fit.buckets == [5, 10]
    assert fit.p_hat is not None


def test_unfittable_returns_none_not_a_guess():
    fit = fit_horizon({5: 0.0, 10: 0.0})
    assert fit.p_hat is None and fit.h50 is None
    assert fit.excluded_buckets == [5, 10]


def test_no_decay_gives_no_half_life():
    fit = fit_horizon({5: 1.0, 10: 1.0})
    assert fit.p_hat == pytest.approx(1.0)
    assert fit.h50 is None, "a non-decaying agent has no half-life"


def test_variance_by_bucket():
    # bucket 5: p = 1.0, 0.5 -> sample var = (0.25+0.25)/1 = 0.125... recompute:
    # mean=0.75, devs 0.25/-0.25, sum sq=0.125, /(n-1)=0.125
    v = variance_by_bucket({"a": (5, 1.0), "b": (5, 0.5), "c": (10, 0.4)})
    assert v[5] == pytest.approx(0.125)
    assert v[10] == pytest.approx(0.0)


# ============================================================ consistency: C_out


def test_c_out_is_one_when_runs_are_unanimous():
    assert c_out_task([True] * 4) == 1.0
    assert c_out_task([False] * 4) == 1.0


@pytest.mark.parametrize("outcomes,p_hat,expected", [
    ([True, False], 0.5, 0.0),                                  # (2*0.5-1)^2
    ([True, True, True, False], 0.75, 0.25),                    # (2*0.75-1)^2
    ([True, False, False, False], 0.25, 0.25),                  # symmetric
    ([True] * 3 + [False] * 5, 0.375, 0.0625),                  # (2*0.375-1)^2
    ([True] * 7 + [False], 0.875, 0.5625),                      # (2*0.875-1)^2
])
def test_c_out_is_graded_in_p_hat(outcomes, p_hat, expected):
    """HAL normalises the Bernoulli variance by its MAXIMUM (0.25), not by itself:

        C_out,t = 1 - p(1-p)/0.25 = (2p - 1)^2

    Values hand-computed from that identity. This is the corrected formula —
    CLAUDE.md specified sample-variance / p(1-p), which for binary outcomes is
    always K/(K-1) and collapses to a 0-or-1 unanimity indicator. Checked against
    hal.cs.princeton.edu/reliability/methodology.
    """
    assert sum(outcomes) / len(outcomes) == pytest.approx(p_hat)
    assert c_out_task(outcomes) == pytest.approx(expected)
    assert c_out_task(outcomes) == pytest.approx(1 - p_hat * (1 - p_hat) / 0.25)


def test_c_out_is_symmetric_around_a_coin_flip():
    """Consistently failing is as *consistent* as consistently passing — the metric
    measures agreement between runs, not quality."""
    assert c_out_task([True] * 3 + [False]) == c_out_task([False] * 3 + [True])
    assert c_out_task([True, False]) == 0.0, "a coin flip is minimally consistent"


def test_c_out_is_none_for_a_single_run():
    """(2p-1)^2 would return 1.0 for K=1, since p is then 0 or 1 — perfect
    consistency claimed from one observation. Partially complete campaigns have
    K=1 tasks, so this must not score."""
    assert c_out_task([True]) is None
    assert c_out_task([False]) is None
    assert c_out_task([]) is None


def test_c_out_averages_over_tasks():
    # a: p=1 -> 1.0 ;  b: p=0.5 -> 0.0  =>  mean 0.5
    assert c_out({"a": [True] * 4, "b": [True, False, True, False]}) == pytest.approx(0.5)


def test_c_out_skips_unscoreable_tasks_rather_than_zeroing_them():
    """A K=1 task must not drag the average toward either extreme."""
    assert c_out({"a": [True] * 4, "b": [True]}) == pytest.approx(1.0)


# ============================================================ consistency: trajectory


def test_js_distance_bounds():
    assert js_distance(["a", "b"], ["a", "b"]) == pytest.approx(0.0)
    # disjoint supports -> JS divergence = 1 bit -> distance = 1
    assert js_distance(["a", "a"], ["b", "b"]) == pytest.approx(1.0)


def test_js_distance_hand_computed():
    # P = {a:1}, Q = {a:0.5, b:0.5}, M = {a:0.75, b:0.25}
    # JSD = 0.5*[1*log2(1/0.75)] + 0.5*[0.5*log2(0.5/0.75) + 0.5*log2(0.5/0.25)]
    expected_div = 0.5 * math.log2(1 / 0.75) + 0.5 * (
        0.5 * math.log2(0.5 / 0.75) + 0.5 * math.log2(0.5 / 0.25))
    assert js_distance(["a"], ["a", "b"]) == pytest.approx(math.sqrt(expected_div))


def test_js_distance_ignores_order():
    assert js_distance(["a", "b"], ["b", "a"]) == pytest.approx(0.0)


def test_levenshtein_and_similarity():
    assert levenshtein(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert levenshtein(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert levenshtein(["a", "b"], ["a", "b", "c"]) == 1
    # 1 - 1/3
    assert sequence_similarity(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(2 / 3)


def test_sequence_similarity_catches_order_where_js_cannot():
    a, b = ["x", "y"], ["y", "x"]
    assert js_distance(a, b) == pytest.approx(0.0)      # same action mix
    assert sequence_similarity(a, b) == pytest.approx(0.0)   # both positions differ


def test_c_traj_metrics_over_pairs():
    seqs = {"t1": [["a", "b"], ["a", "b"], ["a", "x"]]}
    # pairs: (1,2) identical -> sim 1 ; (1,3) & (2,3) -> sim 0.5 each
    assert c_traj_s(seqs) == pytest.approx((1.0 + 0.5 + 0.5) / 3)
    assert c_traj_d(seqs) is not None


def test_c_traj_is_none_without_two_successful_runs():
    assert c_traj_s({}) is None
    assert c_traj_d({}) is None


# ============================================================ consistency: C_res / C_conf


def test_c_res_is_one_when_resources_are_identical():
    records = [rec(k=i, wall_time_s=10.0, api_calls=7, n_actions=5, error_count=0,
                   cost_usd=None) for i in range(3)]
    assert c_res({"t1": records}) == pytest.approx(1.0)


def test_c_res_penalises_variance():
    steady = [rec(k=i, wall_time_s=10.0, api_calls=7, n_actions=5, error_count=0)
              for i in range(3)]
    jittery = [rec(k=i, wall_time_s=w, api_calls=c, n_actions=a, error_count=e)
               for i, (w, c, a, e) in enumerate([(1.0, 2, 1, 0), (50.0, 40, 30, 9),
                                                 (10.0, 9, 6, 3)])]
    assert c_res({"t1": steady}) > c_res({"t1": jittery})


def test_unpriced_cost_contributes_no_cv():
    """cost_usd=None must not be read as zero variance or as a zero value."""
    records = [rec(k=i, wall_time_s=10.0, api_calls=7, n_actions=5, error_count=0,
                   cost_usd=None) for i in range(3)]
    assert c_res({"t1": records}) == pytest.approx(1.0)


def test_c_conf_uses_only_parsed_confidences():
    records = [rec(k=0, confidence=0.8), rec(k=1, confidence=0.8), rec(k=2, confidence=None)]
    assert c_conf({"t1": records}) == pytest.approx(1.0)


# ============================================================ predictability


def test_brier_hand_computed():
    # (0.9-1)^2 = 0.01 ; (0.2-0)^2 = 0.04 ; mean 0.025 -> 1 - 0.025
    assert brier_score([(0.9, 1), (0.2, 0)]) == pytest.approx(0.975)


def test_brier_range_is_zero_to_one():
    """Max squared error per episode is 1, so P_brier floors at 0 — never negative."""
    assert brier_score([(1.0, 0), (0.0, 1)]) == pytest.approx(0.0)   # perfectly wrong
    assert brier_score([(1.0, 1), (0.0, 0)]) == pytest.approx(1.0)   # perfectly right
    assert brier_score([(0.5, 1), (0.5, 0)]) == pytest.approx(0.75)  # maximally unsure


def test_ece_hand_computed():
    # bin 0.9-1.0 holds both; acc = 0.5, conf = 0.95 -> ECE = |0.5-0.95| = 0.45
    assert expected_calibration_error([(0.9, 1), (1.0, 0)]) == pytest.approx(0.45)


def test_ece_is_zero_for_a_calibrated_agent():
    pairs = [(0.95, 1)] * 19 + [(0.95, 0)]      # 95% confident, 95% correct
    assert expected_calibration_error(pairs) == pytest.approx(0.0, abs=0.01)


def test_auroc_hand_computed():
    # pos {0.9, 0.8}, neg {0.4}: both concordant -> 2/2 = 1.0
    assert auroc([(0.9, 1), (0.8, 1), (0.4, 0)]) == pytest.approx(1.0)
    # fully inverted
    assert auroc([(0.1, 1), (0.9, 0)]) == pytest.approx(0.0)


def test_auroc_counts_ties_as_half():
    assert auroc([(0.5, 1), (0.5, 0)]) == pytest.approx(0.5)


def test_auroc_undefined_without_both_outcomes():
    assert auroc([(0.9, 1), (0.8, 1)]) is None


def test_constant_confidence_is_visible_as_degenerate_auroc():
    """The failure mode observed live: an agent that always answers 100."""
    pairs = [(1.0, 1)] * 8 + [(1.0, 0)] * 2
    assert auroc(pairs) == pytest.approx(0.5), "no discrimination"
    assert brier_score(pairs) == pytest.approx(0.8)   # still looks respectable


def test_profile_reports_class_balance_behind_the_scores():
    """A perfect Brier off one failure must not look like a perfect Brier off fifty.

    Measured on the 2026-08-01 campaign: 47 scored baseline episodes, 46 passes
    with confidence 1.0 and a single failure at 0.0, giving P_brier = P_auroc =
    1.000. The arithmetic is right and the evidence is one episode; nothing in
    the profile said so, so the counts are part of the profile now.
    """
    records = [rec("t1", k=i, success=True, confidence=1.0) for i in range(46)]
    records.append(rec("t1", k=46, success=False, confidence=0.0))
    records.append(rec("t1", k=47, success=False, confidence=None))   # unparsed

    profile = predictability_profile(records)
    assert profile["P_brier"] == pytest.approx(1.0)
    assert profile["n_scored"] == 47
    assert profile["n_unscored"] == 1        # exhausted-iterator bug would say 0
    assert profile["n_positive"] == 46
    assert profile["n_negative"] == 1
    assert profile["minority_class"] == 1

    # Balanced sample, same perfect score — distinguishable only by the counts.
    balanced = ([rec("t2", k=i, success=True, confidence=1.0) for i in range(20)]
                + [rec("t2", k=20 + i, success=False, confidence=0.0) for i in range(20)])
    other = predictability_profile(balanced)
    assert other["P_brier"] == pytest.approx(profile["P_brier"])
    assert other["minority_class"] == 20


def test_profile_accepts_a_generator_without_losing_the_unscored_count():
    """`_pairs` consumes the iterable; a second pass over it used to see nothing."""
    def gen():
        yield rec("t1", k=0, success=True, confidence=1.0)
        yield rec("t1", k=1, success=False, confidence=None)

    profile = predictability_profile(gen())
    assert profile["n_scored"] == 1 and profile["n_unscored"] == 1


# ============================================================ robustness


def test_robustness_ratio_hand_computed():
    base = [rec("t1", k=i, success=s) for i, s in enumerate([True, True, True, True])]
    pert = [rec("t1", k=i, success=s, perturbation="prompt")
            for i, s in enumerate([True, True, False, False])]
    detail = robustness_ratio(base, pert)
    assert detail["acc_baseline"] == pytest.approx(1.0)
    assert detail["acc_perturbed"] == pytest.approx(0.5)
    assert detail["ratio"] == pytest.approx(0.5)


def test_robustness_ratio_is_clipped_at_one():
    base = [rec("t1", k=0, success=False), rec("t1", k=1, success=True)]
    pert = [rec("t1", k=0, success=True, perturbation="fault"),
            rec("t1", k=1, success=True, perturbation="fault")]
    assert robustness_ratio(base, pert)["ratio"] == pytest.approx(1.0)


def test_robustness_compares_only_shared_tasks():
    """Otherwise the ratio measures task difficulty, not robustness."""
    base = [rec("t1", success=True), rec("t2", success=False)]
    pert = [rec("t1", success=True, perturbation="prompt")]
    detail = robustness_ratio(base, pert)
    assert detail["n_tasks"] == 1
    assert detail["acc_baseline"] == pytest.approx(1.0)   # t2 excluded


def test_zero_baseline_gives_none_not_zero():
    base = [rec("t1", success=False)]
    pert = [rec("t1", success=False, perturbation="fault")]
    assert robustness_ratio(base, pert)["ratio"] is None


def test_robustness_profile_averages_present_arms():
    records = (
        [rec("t1", k=i, success=True) for i in range(2)]
        + [rec("t1", k=i, success=(i == 0), perturbation="prompt") for i in range(2)]
        + [rec("t1", k=i, success=True, perturbation="fault") for i in range(2)]
    )
    profile = robustness_profile(records)
    assert profile["R_prompt"] == pytest.approx(0.5)
    assert profile["R_fault"] == pytest.approx(1.0)
    assert profile["R_struct"] is None
    assert profile["R_Rob"] == pytest.approx(0.75)
