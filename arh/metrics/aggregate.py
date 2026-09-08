"""Dimension scores, the overall R, and the metrics.json writer.

    R = (R_Con + R_Pred + R_Rob) / 3

Every slot that could not be computed is `null` with a reason recorded beside
it. A missing measurement is never filled with a default: CLAUDE.md forbids
estimated metric values, and a fabricated slot would propagate into R.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from arh.config import PROFILE_TEMPERATURE
from arh.metrics.consistency import consistency_profile
from arh.metrics.horizon import fit_horizon, variance_by_bucket
from arh.metrics.pass_k import (
    pass_1_by_bucket,
    pass_k_curve,
    pass_k_curve_by_bucket,
    successes_by_task,
)
from arh.metrics.predictability import predictability_profile
from arh.metrics.robustness import robustness_profile
from arh.runner.record import EpisodeRecord, git_sha, read_records

TIER1_FIELDS = ("pass_k", "horizon", "R_Con", "R_Pred", "R")


def compute_metrics(records: Iterable[EpisodeRecord]) -> dict:
    """The full 12-slot profile, computed from episode records alone."""
    records = list(records)
    if not records:
        return {"error": "no episodes", "n_episodes": 0}

    # The reliability profile describes the unperturbed agent *without* the
    # intervention; perturbed arms exist only to be compared against it inside
    # the robustness dimension, and intervention episodes are a separate arm
    # reported by compare_arms(). Letting them in here would quietly mix the
    # before and after populations into one headline pass^k.
    baseline, profile_temp, temps_present = _profile_population(records)
    scored = baseline or records

    curve = pass_k_curve(scored)
    s_by_bucket = pass_1_by_bucket(scored)
    fit = fit_horizon(s_by_bucket)

    per_task_p = {}
    for task_id, outcomes in successes_by_task(scored).items():
        bucket = next(r.bucket for r in scored if r.task_id == task_id)
        per_task_p[task_id] = (bucket, sum(outcomes) / len(outcomes))

    consistency = consistency_profile(scored)
    predictability = predictability_profile(scored)
    robustness = robustness_profile(records)

    dims = {
        "R_Con": consistency["R_Con"],
        "R_Pred": predictability["R_Pred"],
        "R_Rob": robustness["R_Rob"],
    }
    available = [v for v in dims.values() if v is not None]
    overall = sum(available) / len(available) if available else None

    ks = sorted(curve)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "n_episodes": len(records),
        "n_baseline_episodes": len(baseline),
        # Which sampling condition the profile above describes. Never omit it: a
        # reader cannot otherwise tell a single-temperature study from one where
        # a second condition was collected and excluded.
        "profile_temperature": profile_temp,
        "conditions": {
            "provider": sorted({r.provider for r in records}),
            "agent_models": sorted({r.agent_model for r in records}),
            "temperatures": sorted({r.temperature for r in records}),
            "baseline_temperatures": temps_present,
            "thinking_levels": sorted({r.thinking_level for r in records}),
            "perturbations": sorted({r.perturbation for r in records}),
        },
        "langsmith_projects": sorted(
            {r.langsmith_project for r in records if r.langsmith_project}
        ),
        "pass_k": {str(k): curve[k] for k in ks},
        "pass_k_by_bucket": {
            str(bucket): {str(k): v for k, v in sorted(bucket_curve.items())}
            for bucket, bucket_curve in pass_k_curve_by_bucket(scored).items()
        },
        "headline": {
            "pass_1": curve.get(1),
            "pass_k_max": curve.get(ks[-1]) if ks else None,
            "k_max": ks[-1] if ks else None,
            "delta_points": (
                None if not ks or curve.get(1) is None
                else (curve[1] - curve[ks[-1]]) * 100
            ),
            "p_hat": fit.p_hat,
            "h50": fit.h50,
        },
        "horizon": {
            "s_by_bucket": {str(b): s for b, s in s_by_bucket.items()},
            "fit": fit.as_dict(),
            "variance_by_bucket": {
                str(b): v for b, v in variance_by_bucket(per_task_p).items()
            },
        },
        "consistency": consistency,
        "predictability": predictability,
        "robustness": robustness,
        "dimensions": dims,
        "R": overall,
        # The pre-registered arm keeps the `intervention` key it has always had, so
        # existing readers (report tables, the README block) keep working unchanged.
        "intervention": compare_arms(records),   # None until Phase 5 has run
        # Every treated variant, keyed by name. Reported side by side rather than
        # merged: the post-hoc arm is a declared deviation and must never stand in
        # for the pre-registered result.
        "intervention_by_variant": {
            v: compare_arms(records, v)
            for v in sorted({r.intervention_variant for r in records if r.intervention})
        } or None,
        # Task-specification regimes, reported separately from R_Rob on purpose
        # (see _spec_regimes). None until the `goal` arm has run.
        "spec_regimes": _spec_regimes(records),
        # T0 vs T7 side by side. None until a second sampling condition exists.
        "sampling_regimes": _sampling_regimes(records),
        "incomplete": _incomplete(dims, curve, fit),
    }


def _profile_population(
    records: list[EpisodeRecord],
) -> tuple[list[EpisodeRecord], float | None, list[float]]:
    """The unperturbed, untreated episodes at **one** sampling temperature.

    The perturbation and intervention filters here have always been about not
    mixing populations into one headline. Temperature is the same kind of split
    and was missing: `PLANS["full"]` runs T0 and T7, so on a full campaign the
    profile would have averaged two sampling conditions into one pass^k, C_out
    and P_brier — a number belonging to neither, with nothing in the output
    saying so and no error raised.

    With one temperature present this is a no-op, which is why it does not move
    any number already published from the 288 smoke episodes.

    Returns (episodes, the temperature they were taken at, all temperatures the
    untreated arm covers).
    """
    baseline = [r for r in records if r.perturbation == "none" and not r.intervention]
    temps = sorted({r.temperature for r in baseline})
    if len(temps) <= 1:
        return baseline, (temps[0] if temps else None), temps

    # The canonical condition, when it is present. Falling back to the lowest
    # temperature rather than to "whichever has more episodes": a population
    # chosen by episode count would silently change identity as a campaign
    # collects, so the same metrics.json field would mean different things on
    # different days.
    chosen = PROFILE_TEMPERATURE if PROFILE_TEMPERATURE in temps else temps[0]
    return [r for r in baseline if r.temperature == chosen], chosen, temps


def _sampling_regimes(records: list[EpisodeRecord]) -> dict | None:
    """T0 vs T7 on the untreated arm, paired on the cells both conditions ran.

    The gap is the point, not an inconvenience: variance that disappears at
    temperature 0 is stochastic, and variance that survives it is systematic and
    belongs to the agent's policy. Reported separately from the profile for the
    same reason `spec_regimes` is — folding a second condition into R_Con would
    move an already-published number.
    """
    baseline = [r for r in records if r.perturbation == "none" and not r.intervention]
    temps = sorted({r.temperature for r in baseline})
    if len(temps) < 2:
        return None

    by_temp = {t: [r for r in baseline if r.temperature == t] for t in temps}
    cells = [{(r.task_id, r.k_index) for r in rs} for rs in by_temp.values()]
    shared = set.intersection(*cells)
    pair = lambda rs: [r for r in rs if (r.task_id, r.k_index) in shared]
    profiles = {f"{t:.1f}": _arm_profile(pair(by_temp[t])) for t in temps}

    low, high = profiles[f"{temps[0]:.1f}"], profiles[f"{temps[-1]:.1f}"]
    points = lambda x, y: None if x is None or y is None else (y - x) * 100
    return {
        "by_temperature": profiles,
        "profile_temperature": PROFILE_TEMPERATURE,
        "n_cells_paired": len(shared),
        # Signed from the lowest temperature to the highest, so a negative number
        # always means "sampling noise costs this much".
        "delta": {
            "from_temperature": temps[0],
            "to_temperature": temps[-1],
            "accuracy_points": points(low["accuracy"], high["accuracy"]),
            "pass_1_points": points(low["pass_1"], high["pass_1"]),
            "pass_k_max_points": points(low["pass_k_max"], high["pass_k_max"]),
            "R_Con": None if low["R_Con"] is None or high["R_Con"] is None
                     else high["R_Con"] - low["R_Con"],
        },
    }


def _spec_regimes(records: list[EpisodeRecord]) -> dict | None:
    """`enumerated` vs `goal-only` task specifications, side by side.

    Deliberately NOT part of R_Rob. All four wordings behind R_prompt enumerate
    every tool call, so R_prompt measures brittleness to *rewording* while this
    measures whether the agent can plan a decomposition at all. Averaging the
    two into one robustness score would conflate two different failures and
    would also retroactively move an already-reported R_Rob.

    This is where a horizon collapse can appear: under enumerated specs each
    step is a transcription of one clause, so p_hat pins at 1.0 by construction.
    """
    goal = [r for r in records if r.perturbation == "goal" and not r.intervention]
    if not goal:
        return None
    enumerated = [r for r in records if r.perturbation == "none" and not r.intervention]
    if not enumerated:
        return None

    # Paired on the cells both regimes actually ran, so a half-finished `goal`
    # arm cannot look like a collapse merely by covering different tasks.
    shared = {(r.task_id, r.k_index, r.temperature) for r in goal} & {
        (r.task_id, r.k_index, r.temperature) for r in enumerated
    }
    pair = lambda rs: [r for r in rs if (r.task_id, r.k_index, r.temperature) in shared]
    a, b = _arm_profile(pair(enumerated)), _arm_profile(pair(goal))
    points = lambda x, y: None if x is None or y is None else (y - x) * 100
    return {
        "enumerated": a,
        "goal_only": b,
        "n_cells_paired": len(shared),
        "delta": {
            "accuracy_points": points(a["accuracy"], b["accuracy"]),
            "pass_1_points": points(a["pass_1"], b["pass_1"]),
            "pass_k_max_points": points(a["pass_k_max"], b["pass_k_max"]),
            "p_hat": None if a["p_hat"] is None or b["p_hat"] is None
                     else b["p_hat"] - a["p_hat"],
        },
    }


def _cell(record: EpisodeRecord) -> tuple:
    """The comparison unit: everything about a run except which arm it is in."""
    return (record.task_id, record.k_index, record.temperature, record.perturbation)


def _arm_profile(records: list[EpisodeRecord]) -> dict:
    """The slots the before/after table needs, for one arm."""
    curve = pass_k_curve(records)
    ks = sorted(curve)
    s_by_bucket = pass_1_by_bucket(records)
    fit = fit_horizon(s_by_bucket)
    consistency = consistency_profile(records)
    predictability = predictability_profile(records)

    def mean(attr: str) -> float | None:
        values = [getattr(r, attr) for r in records if getattr(r, attr) is not None]
        return sum(values) / len(values) if values else None

    return {
        "n_episodes": len(records),
        "accuracy": sum(r.success for r in records) / len(records) if records else None,
        "pass_k": {str(k): curve[k] for k in ks},
        "pass_1": curve.get(1),
        "pass_k_max": curve.get(ks[-1]) if ks else None,
        "k_max": ks[-1] if ks else None,
        "s_by_bucket": {str(b): s for b, s in s_by_bucket.items()},
        "p_hat": fit.p_hat,
        "h50": fit.h50,
        "R_Con": consistency["R_Con"],
        "R_Pred": predictability["R_Pred"],
        # Cost is carried in tokens and calls as well as dollars. Dollars alone
        # would be the wrong unit even now that Gemini prices are verified and
        # backfilled: free-tier requests bill $0, so cost_usd is notional while
        # calls and tokens are what the daily quota actually meters.
        "mean_api_calls": mean("api_calls"),
        "mean_n_actions": mean("n_actions"),
        "mean_total_tokens": (
            None if not records
            else sum(r.input_tokens + r.output_tokens for r in records) / len(records)
        ),
        "mean_wall_time_s": mean("wall_time_s"),
        "mean_cost_usd": mean("cost_usd"),
        "mean_rollbacks": mean("n_rollbacks"),
        "verifier_model_calls": sum(r.n_verifier_model_calls for r in records),
        "failure_modes": _failure_modes(records),
    }


def _failure_modes(records: list[EpisodeRecord]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in records:
        if not r.success:
            counts[r.failure_mode or "unlabelled"] += 1
    return dict(sorted(counts.items()))


def _ratio(after: float | None, before: float | None) -> float | None:
    if after is None or before in (None, 0):
        return None
    return after / before


def compare_arms(records: Iterable[EpisodeRecord],
                 variant: str = "pruned") -> dict | None:
    """Control vs one intervention variant, over the cells both arms actually ran.

    Returns None when that variant ran no episodes — the honest answer before the
    experiment has been run, rather than a table of zeros.

    The comparison is **paired**: only (task, k, temperature, perturbation) cells
    present in both arms are counted. An unpaired comparison would let a
    part-finished intervention arm that happens to cover the short buckets beat a
    control arm covering all four, and the difference would read as an effect.

    `variant` selects *one* treated arm. Filtering on `r.intervention` alone would
    pool the pre-registered mechanism with the declared post-hoc one, and since the
    pre-registered arm scores 0/16 on `pipeline` while the post-hoc arm exists
    precisely to fix that, the blend would report a middling effect belonging to
    neither — a number with no mechanism behind it, and nothing in the output
    saying so.
    """
    records = list(records)
    control = [r for r in records if not r.intervention]
    treated = [r for r in records
               if r.intervention and r.intervention_variant == variant]
    if not treated:
        return None

    shared = {_cell(r) for r in control} & {_cell(r) for r in treated}
    paired_control = [r for r in control if _cell(r) in shared]
    paired_treated = [r for r in treated if _cell(r) in shared]

    before = _arm_profile(paired_control)
    after = _arm_profile(paired_treated)

    deltas = {
        "pass_1_points": _points(after["pass_1"], before["pass_1"]),
        "pass_k_max_points": _points(after["pass_k_max"], before["pass_k_max"]),
        "accuracy_points": _points(after["accuracy"], before["accuracy"]),
        "p_hat": _diff(after["p_hat"], before["p_hat"]),
        "h50": _diff(after["h50"], before["h50"]),
        "R_Con": _diff(after["R_Con"], before["R_Con"]),
        "R_Pred": _diff(after["R_Pred"], before["R_Pred"]),
        "cost_multiple_tokens": _ratio(after["mean_total_tokens"], before["mean_total_tokens"]),
        "cost_multiple_api_calls": _ratio(after["mean_api_calls"], before["mean_api_calls"]),
        "cost_multiple_usd": _ratio(after["mean_cost_usd"], before["mean_cost_usd"]),
    }

    # The same ratios over cells both arms *completed*, which is the only
    # like-for-like cost of the mechanism. The headline ratios above average over
    # whichever episodes each arm produced, and an arm that kills an episode at
    # step 2 books a cheap episode: measured here, 14 `verifier_exhausted` failures
    # drag the treated mean to 0.63x the control and the intervention reads as a
    # third cheaper when it is really failing sooner. Same denominator, opposite
    # conclusion — so both are reported and neither is left to be mistaken for the
    # other.
    won = ({_cell(r) for r in paired_control if r.success}
           & {_cell(r) for r in paired_treated if r.success})
    before_won = _arm_profile([r for r in paired_control if _cell(r) in won])
    after_won = _arm_profile([r for r in paired_treated if _cell(r) in won])
    deltas.update({
        "n_cells_completed_by_both": len(won),
        "cost_multiple_tokens_completed": _ratio(
            after_won["mean_total_tokens"], before_won["mean_total_tokens"]),
        "cost_multiple_api_calls_completed": _ratio(
            after_won["mean_api_calls"], before_won["mean_api_calls"]),
        "cost_multiple_usd_completed": _ratio(
            after_won["mean_cost_usd"], before_won["mean_cost_usd"]),
    })

    unpaired = {
        "control_only": len(control) - len(paired_control),
        "intervention_only": len(treated) - len(paired_treated),
    }
    return {
        "n_paired_cells": len(shared),
        # Which treated mechanism this row describes. Carried in the payload so a
        # comparison lifted out of metrics.json cannot be mistaken for the other arm.
        "variant": variant,
        "preregistered": variant == "pruned",
        "unpaired_episodes_excluded": unpaired,
        "k_max_comparable": before["k_max"] == after["k_max"],
        "control": before,
        "intervention": after,
        "delta": deltas,
        "warnings": _comparison_warnings(before, after, deltas),
    }


def _comparison_warnings(before: dict, after: dict, delta: dict) -> list[str]:
    """Checks that the measured difference is attributable to the intervention.

    A before/after table is only evidence if the treated arm actually did
    something different. These catch the cases where it did not — a wiring slip
    that ran the treated arm with the intervention off, or a verifier that never
    fired — which otherwise present as a clean effect built from sampling noise.
    """
    warnings: list[str] = []
    rollbacks = after.get("mean_rollbacks") or 0.0
    checks = after.get("mean_rollbacks") is not None

    gained = (delta.get("pass_k_max_points") or 0) > 0 or (delta.get("accuracy_points") or 0) > 0
    if gained and checks and rollbacks == 0:
        warnings.append(
            "the treated arm scored higher but never rolled back: with zero "
            "interventions the arms differ for some reason other than the "
            "intervention (check the arm wiring and that the verifier fired)")

    if rollbacks > 0 and (after.get("n_episodes") or 0) and not after.get("mean_n_actions"):
        warnings.append("rollbacks recorded but no actions — trajectory accounting is broken")

    if delta.get("cost_multiple_tokens") is not None and rollbacks > 0 \
            and delta["cost_multiple_tokens"] <= 1.0:
        # Two very different causes, and blaming the wrong one sends the reader to
        # the wrong file. Distinguish them by trajectory length rather than by
        # failure mode: what makes an episode cheap is ending sooner, and an
        # episode can end early under any label (or none). If the treated arm also
        # took fewer actions, its mean is simply over shorter episodes — a
        # population difference, not broken accounting. If it took just as many
        # actions for no more tokens, the number really is unexplained.
        shorter = (after.get("mean_n_actions") or 0) < (before.get("mean_n_actions") or 0)
        completed = delta.get("cost_multiple_tokens_completed")
        if shorter:
            warnings.append(
                f"the treated arm used {delta['cost_multiple_tokens']:.2f}x the control's "
                f"tokens, but also only {after['mean_n_actions']:.1f} actions per episode "
                f"against {before['mean_n_actions']:.1f} — its episodes ended sooner, so "
                f"this must not be read as the intervention being cheaper"
                + (f"; over the {delta.get('n_cells_completed_by_both')} cells both arms "
                   f"completed it is {completed:.2f}x" if completed is not None else ""))
        else:
            warnings.append(
                "rollbacks occurred yet the treated arm used no more tokens than the "
                "control — retries should cost something, so token accounting is suspect")

    if before.get("n_episodes") != after.get("n_episodes"):
        warnings.append(
            f"arms have different episode counts after pairing "
            f"({before.get('n_episodes')} vs {after.get('n_episodes')}) — "
            f"the comparison is not balanced")
    return warnings


def _points(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return (after - before) * 100


def _diff(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return after - before


def _incomplete(dims: dict, curve: dict, fit) -> list[str]:
    """Named reasons for every null Tier-1 slot, so gaps are legible."""
    reasons = []
    if not curve:
        reasons.append("pass_k: no task has a complete run set")
    if fit.p_hat is None:
        reasons.append("horizon: no bucket has s(B) > 0, log-fit not identifiable")
    elif fit.excluded_buckets:
        reasons.append(
            f"horizon: buckets {fit.excluded_buckets} floored at s(B)=0 and excluded")
    for name, value in dims.items():
        if value is None:
            reasons.append(f"{name}: not computable from the episodes present")
    return reasons


def write_metrics(records: Iterable[EpisodeRecord], out_path: Path) -> dict:
    metrics = compute_metrics(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return metrics


def metrics_from(source: Path, out_path: Path) -> dict:
    """`arh metrics --from results/raw/` — recompute everything from raw episodes."""
    return write_metrics(read_records(source), out_path)
