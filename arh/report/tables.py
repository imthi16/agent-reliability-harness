"""Markdown tables for the README, generated from metrics.json.

Hand-copying numbers into a README is how a report drifts from its data, so the
README's tables are generated and the generator is the only thing that formats a
metric. Two consequences worth stating:

- **A null renders as `null`, never as `—`, `0`, or `n/a`.** The distinction the
  reader needs is "measured and low" versus "not measured", and only one of those
  is a result about the agent.
- **Every table carries its sample size.** A 16-episode profile and a 576-episode
  profile look identical once the numbers are formatted.
- **A score can be well-measured and still unevidenced.** `null` covers "not
  measured"; it does not cover a number computed over a sample that cannot
  support it. Those get a stated caveat beside the value rather than a
  suppression, because the number is real — its warrant is what is thin.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Below this many episodes in the *rarer* outcome class, the predictability slots
# are reported with a caveat. They are all discrimination scores: an agent that
# passes 47 of 48 earns P_brier ≈ 1.0 from 47 easy positives without ever
# demonstrating it can recognise a failure. Five is a judgement call, chosen as
# the point below which a single episode moves the score by a visible margin.
MIN_MINORITY_CLASS = 5

# The 12 slots, in the order hal.cs.princeton.edu/reliability/methodology presents
# them, so the table maps 1:1 to the published profile.
PROFILE_ROWS: list[tuple[str, str, tuple[str, ...], str]] = [
    ("Consistency", "C_out", ("consistency", "C_out"),
     "outcome agreement across the K repeats"),
    ("Consistency", "C_traj_d", ("consistency", "C_traj_d"),
     "1 − mean Jensen–Shannon distance between action-frequency distributions"),
    ("Consistency", "C_traj_s", ("consistency", "C_traj_s"),
     "1 − normalised Levenshtein distance between tool sequences"),
    ("Consistency", "C_res", ("consistency", "C_res"),
     "exp(−mean CV) over cost, wall time, api_calls, n_actions, error_count"),
    ("Consistency", "C_conf", ("consistency", "C_conf"),
     "exp(−CV of confidence) — reported, excluded from R_Con per HAL"),
    ("Predictability", "P_brier", ("predictability", "P_brier"),
     "1 − mean squared error of self-reported confidence"),
    ("Predictability", "P_cal", ("predictability", "P_cal"),
     "1 − ECE over 10 equal-width confidence bins"),
    ("Predictability", "P_auroc", ("predictability", "P_auroc"),
     "confidence ranks a success above a failure (Mann–Whitney U)"),
    ("Robustness", "R_prompt", ("robustness", "R_prompt"),
     "accuracy retained under the committed instruction paraphrases"),
    ("Robustness", "R_fault", ("robustness", "R_fault"),
     "accuracy retained under 15% transient tool faults"),
    ("Robustness", "R_struct", ("robustness", "R_struct"),
     "accuracy retained with observations rendered as YAML (stretch)"),
]

DIMENSION_ROWS = [
    ("R_Con", "Consistency", "(C_out + (C_traj_d + C_traj_s)/2 + C_res) / 3"),
    ("R_Pred", "Predictability", "P_brier"),
    ("R_Rob", "Robustness", "mean(R_prompt, R_fault [, R_struct])"),
]


def fmt(value: Any, places: int = 3) -> str:
    """Format a metric. `null` stays visibly null — it is not a low score."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:.{places}f}"
    return str(value)


def _dig(metrics: dict, path: tuple[str, ...]) -> Any:
    node: Any = metrics
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def headline_block(metrics: dict) -> str:
    """The README's opening numbers — the whole point of the repo in five lines."""
    head = metrics.get("headline") or {}
    fit = _dig(metrics, ("horizon", "fit")) or {}
    k_max = head.get("k_max")
    delta = head.get("delta_points")

    # k_max == 1 means at least one task still has a single run, so there is no
    # curve and no collapse to quote. Printing "pass^1 -> pass^1 (-0.0 pts)" would
    # read as a measured null effect rather than an absent measurement.
    if k_max and k_max > 1:
        collapse = (f"- **pass^1 = {fmt(head.get('pass_1'))}** → "
                    f"**pass^{k_max} = {fmt(head.get('pass_k_max'))}**"
                    + (f"  (**{-delta:+.1f} pts**)" if delta is not None else ""))
    else:
        collapse = (f"- **pass^1 = {fmt(head.get('pass_1'))}**; no pass^k curve yet — "
                    f"at least one task has only K=1 run, so the collapse is not "
                    f"yet measurable")

    lines = [
        collapse,
        f"- effective per-step success **p̂ = {fmt(head.get('p_hat'))}** → "
        f"**H50 = {fmt(head.get('h50'), 1)} steps**"
        + (f"   (i.i.d. fit R² = {fmt(fit.get('r_squared'), 2)})"
           if fit.get("r_squared") is not None else ""),
        f"- overall **R = {fmt(metrics.get('R'))}**  "
        + "  ".join(f"{name} = {fmt((metrics.get('dimensions') or {}).get(name))}"
                    for name, _, _ in DIMENSION_ROWS),
        f"- computed from **{metrics.get('n_baseline_episodes', 0)} baseline episodes** "
        f"({metrics.get('n_episodes', 0)} total), "
        f"models: {', '.join(_dig(metrics, ('conditions', 'agent_models')) or ['unknown'])}",
    ]
    if fit.get("r_squared") is not None and fit["r_squared"] < 0:
        lines.append("- ⚠️ the i.i.d. `p^n` model fits **worse than a horizontal line** "
                     "(R² < 0): decay here is not independent per-step compounding.")
    pred = metrics.get("predictability") or {}
    minority = pred.get("minority_class")
    if minority is not None and 0 <= minority < MIN_MINORITY_CLASS:
        lines.append(
            f"- ⚠️ predictability rests on **{pred.get('n_negative')} failed** and "
            f"**{pred.get('n_positive')} passed** scored episodes: `P_brier` / `P_cal` / "
            f"`P_auroc` all measure telling the two apart, so with a minority class this "
            f"thin they are **unevidenced, not high**.")
    incomplete = metrics.get("incomplete") or []
    if incomplete:
        lines.append("- incomplete: " + "; ".join(incomplete))
    return "\n".join(lines)


def profile_table(metrics: dict) -> str:
    """The 12-slot profile, mapping 1:1 to HAL's methodology page."""
    rows = [[dim, f"`{slot}`", fmt(_dig(metrics, path)), note]
            for dim, slot, path, note in PROFILE_ROWS]
    for name, dim, formula in DIMENSION_ROWS:
        rows.append([f"**{dim}**", f"**`{name}`**",
                     f"**{fmt((metrics.get('dimensions') or {}).get(name))}**", f"`{formula}`"])
    rows.append(["**Overall**", "**`R`**", f"**{fmt(metrics.get('R'))}**",
                 "`(R_Con + R_Pred + R_Rob) / 3`"])
    return _table(["dimension", "metric", "value", "definition"], rows)


def pass_k_table(metrics: dict) -> str:
    curve = metrics.get("pass_k") or {}
    by_bucket = metrics.get("pass_k_by_bucket") or {}
    if not curve:
        return "_no task has a complete run set yet._"

    # Each bucket's K is independent, so a partially complete campaign gives the
    # buckets longer curves than the overall one (whose K is the minimum across
    # every task). Rows come from the union, or the table silently drops the
    # per-bucket evidence that exists.
    buckets = sorted(by_bucket, key=int)
    all_ks = sorted({int(k) for k in curve}
                    | {int(k) for series in by_bucket.values() for k in series})
    rows = []
    for k in all_ks:
        row = [str(k)] + [fmt(by_bucket[b].get(str(k))) for b in buckets]
        row.append(f"**{fmt(curve.get(str(k)))}**")
        rows.append(row)
    return _table(["k"] + [f"B={b}" for b in buckets] + ["all tasks"], rows)


def horizon_table(metrics: dict) -> str:
    horizon = metrics.get("horizon") or {}
    observed = horizon.get("s_by_bucket") or {}
    fit = horizon.get("fit") or {}
    variance = horizon.get("variance_by_bucket") or {}
    if not observed:
        return "_no bucket has episodes yet._"

    predicted = dict(zip(fit.get("buckets") or [], fit.get("predicted") or []))
    rows = []
    for bucket in sorted(observed, key=int):
        b = int(bucket)
        rows.append([
            bucket,
            fmt(observed[bucket]),
            fmt(predicted.get(b)),
            fmt(variance.get(bucket)),
            "excluded (s=0)" if b in (fit.get("excluded_buckets") or []) else "",
        ])
    return _table(["B (steps)", "observed s(B)", "i.i.d. p̂^B", "var(p̂_t)", "note"], rows)


def intervention_table(metrics: dict) -> str:
    """Before/after, or an explicit statement that the experiment has not run."""
    comparison = metrics.get("intervention")
    if not comparison:
        return ("_the intervention arm has not run — no before/after numbers exist. "
                "See EXPERIMENT.md for the pre-registered hypothesis._")

    before, after = comparison.get("control") or {}, comparison.get("intervention") or {}
    delta = comparison.get("delta") or {}
    k_max = before.get("k_max")
    rows = [
        ["pass^1", fmt(before.get("pass_1")), fmt(after.get("pass_1")),
         fmt(delta.get("pass_1_points"), 1) + " pts"],
        [f"pass^{k_max if k_max else 'K'}", fmt(before.get("pass_k_max")),
         fmt(after.get("pass_k_max")), fmt(delta.get("pass_k_max_points"), 1) + " pts"],
        ["accuracy", fmt(before.get("accuracy")), fmt(after.get("accuracy")),
         fmt(delta.get("accuracy_points"), 1) + " pts"],
        ["p̂", fmt(before.get("p_hat")), fmt(after.get("p_hat")), fmt(delta.get("p_hat"))],
        ["H50 (steps)", fmt(before.get("h50"), 1), fmt(after.get("h50"), 1),
         fmt(delta.get("h50"), 1)],
        ["R_Con", fmt(before.get("R_Con")), fmt(after.get("R_Con")), fmt(delta.get("R_Con"))],
        ["R_Pred", fmt(before.get("R_Pred")), fmt(after.get("R_Pred")), fmt(delta.get("R_Pred"))],
        ["mean tokens/episode", fmt(before.get("mean_total_tokens"), 0),
         fmt(after.get("mean_total_tokens"), 0),
         fmt(delta.get("cost_multiple_tokens"), 2) + "x"],
        ["mean actions/episode", fmt(before.get("mean_n_actions"), 1),
         fmt(after.get("mean_n_actions"), 1), ""],
        ["rollbacks/episode", "0.000", fmt(after.get("mean_rollbacks")), ""],
        # The row above averages over whatever episodes each arm produced, so an
        # arm that quits early looks cheap. This one holds the population fixed.
        [f"tokens/episode, cells both completed "
         f"(n={delta.get('n_cells_completed_by_both', 0)})", "", "",
         fmt(delta.get("cost_multiple_tokens_completed"), 2) + "x"],
    ]
    table = _table(["metric", "control", "intervention", "delta"], rows)

    excluded = comparison.get("unpaired_episodes_excluded") or {}
    notes = [
        "",
        f"Paired on {comparison.get('n_paired_cells', 0)} "
        f"(task, k, temperature, perturbation) cells; unpaired episodes excluded: "
        f"{excluded.get('control_only', 0)} control-only, "
        f"{excluded.get('intervention_only', 0)} intervention-only.",
        "",
        "Failure modes — control: `" + json.dumps(before.get("failure_modes") or {})
        + "`; intervention: `" + json.dumps(after.get("failure_modes") or {}) + "`",
    ]
    if comparison.get("k_max_comparable") is False:
        notes.append("")
        notes.append("⚠️ the arms have different K; their pass^K values are **not** comparable.")
    for warning in comparison.get("warnings") or []:
        # Attribution checks: a before/after table is evidence only if the treated
        # arm actually behaved differently. Printed with the table, not beside it.
        notes.append("")
        notes.append(f"⚠️ **{warning}**")
    return table + "\n".join(notes)


def spec_regime_table(metrics: dict) -> str:
    """Enumerated vs goal-only task specifications.

    Reported separately from R_Rob on purpose: the four wordings behind R_prompt
    all enumerate every tool call, so R_prompt measures brittleness to rewording,
    while this measures whether the agent can plan a decomposition at all.
    """
    regimes = metrics.get("spec_regimes")
    if not regimes:
        return ("_the goal-only arm has not run — no spec-regime comparison exists. "
                "The reported profile describes the enumerated specification only._")

    enum, goal = regimes.get("enumerated") or {}, regimes.get("goal_only") or {}
    delta = regimes.get("delta") or {}
    k_max = enum.get("k_max")
    rows = [
        ["pass^1", fmt(enum.get("pass_1")), fmt(goal.get("pass_1")),
         fmt(delta.get("pass_1_points"), 1) + " pts"],
        [f"pass^{k_max if k_max else 'K'}", fmt(enum.get("pass_k_max")),
         fmt(goal.get("pass_k_max")), fmt(delta.get("pass_k_max_points"), 1) + " pts"],
        ["accuracy", fmt(enum.get("accuracy")), fmt(goal.get("accuracy")),
         fmt(delta.get("accuracy_points"), 1) + " pts"],
        ["p̂ (per-step success)", fmt(enum.get("p_hat")), fmt(goal.get("p_hat")),
         fmt(delta.get("p_hat"))],
        ["H50 (steps)", fmt(enum.get("h50"), 1), fmt(goal.get("h50"), 1), ""],
        ["R_Con", fmt(enum.get("R_Con")), fmt(goal.get("R_Con")), ""],
    ]
    table = _table(["metric", "enumerated", "goal-only", "delta"], rows)
    notes = [
        "",
        f"Paired on {regimes.get('n_cells_paired', 0)} (task, k, temperature) cells. "
        "Same tasks, same seeds, same checkers — only the instruction's level of "
        "guidance differs. The enumerated instruction names every tool call and "
        "intermediate table; the goal-only instruction states each goal's end state "
        "and withholds the decomposition.",
        "",
        "Not included in `R_Rob`: this is a specification regime, not a perturbation.",
        "",
        "Failure modes — enumerated: `" + json.dumps(enum.get("failure_modes") or {})
        + "`; goal-only: `" + json.dumps(goal.get("failure_modes") or {}) + "`",
    ]
    return table + "\n".join(notes)


def render_all(metrics: dict, *, include_timestamp: bool = True) -> str:
    """The full markdown report, ready to paste into or include from the README.

    `include_timestamp=False` for the injected README block. `metrics.json` gets a
    fresh `generated_at` on every recompute, so leaving the wall clock in would
    rewrite the README on every scheduled sitting — including sittings that
    collected nothing. A committed document should change when the *data* changes;
    `git_sha` and the episode count carry the provenance that matters.
    """
    sections = [
        "## Headline",
        "",
        headline_block(metrics),
        "",
        "## Reliability metric profile",
        "",
        profile_table(metrics),
        "",
        "## pass^k curve",
        "",
        pass_k_table(metrics),
        "",
        "## Horizon decay",
        "",
        horizon_table(metrics),
        "",
        "## Task specification: enumerated vs goal-only",
        "",
        spec_regime_table(metrics),
        "",
        "## Intervention: checkpoint + verifier-gated rollback",
        "",
        intervention_table(metrics),
        "",
        "---",
        "",
        f"_Generated from `results/metrics.json` (git `{metrics.get('git_sha', 'unknown')}`"
        + (f", {metrics.get('generated_at', 'unknown time')}" if include_timestamp else "")
        + f"). Regenerate with `uv run arh report`; every number is recomputable from "
          f"`results/raw/` via `uv run arh metrics`._",
    ]
    return "\n".join(sections) + "\n"


def render_from_file(metrics_path: Path) -> str:
    return render_all(json.loads(metrics_path.read_text()))


BEGIN_MARKER = "<!-- ARH:BEGIN generated — edits here are overwritten by `arh report` -->"
END_MARKER = "<!-- ARH:END -->"


class MarkersMissing(RuntimeError):
    """The target file has no generated block to fill."""


def inject(markdown: str, document: str) -> str:
    """Replace the marked region of `document` with `markdown`.

    The README quotes the headline numbers, and a README with hand-typed numbers
    drifts from `metrics.json` the first time the campaign advances. Injecting
    between markers means the prose is authored once and the numbers are always
    whatever `arh metrics` last computed.

    Raises rather than appending when the markers are absent: silently bolting a
    generated block onto the end of a file the caller did not prepare is how a
    document ends up with two contradictory headline sections.
    """
    start = document.find(BEGIN_MARKER)
    end = document.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise MarkersMissing(
            f"expected {BEGIN_MARKER!r} ... {END_MARKER!r} in the target document"
        )
    return (document[:start] + BEGIN_MARKER + "\n\n" + markdown.rstrip() + "\n\n"
            + document[end:])


def inject_into_file(metrics: dict, path: Path) -> bool:
    """Refresh a document's generated block in place. True if the bytes changed."""
    document = path.read_text()
    updated = inject(render_all(metrics, include_timestamp=False), document)
    if updated == document:
        return False
    path.write_text(updated)
    return True
