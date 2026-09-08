"""Figures, rendered from metrics.json only.

Three rules this module enforces, all of them consequences of the anti-scaffolding
section of CLAUDE.md:

1. **Nothing is drawn from nothing.** Every function returns `None` and writes no
   file when the slot it plots is null. A figure that exists is a figure backed by
   episodes; there are no placeholder axes waiting for data.
2. **A null is never drawn as a zero.** `R_Rob = null` means "not measured" and is
   labelled as such. Rendering it as a zero-length bar would read as "the agent
   scored 0 on robustness", which is a fabricated result.
3. **Sample size is on the figure.** Every plot carries the episode count it was
   computed from, so a 16-episode preliminary chart cannot be mistaken for a
   finished one once it is pasted into a README.

Colour choices are not decorative. Horizon buckets are **ordinal** (5 < 10 < 20 <
40), so they take a single-hue light→dark ramp and the reader sees the ordering in
the colour itself; a categorical palette here would imply the buckets are
unordered names. Distinct entities (observed vs fit, control vs intervention) take
categorical slots. Both palettes are validated for CVD separation and lightness,
and every series is also directly labelled, so identity never rests on colour
alone.

The categorical slots carry fixed meanings, and the meanings are the point:
`MEASURED` is real recorded data, `FLAGGED` marks the one result this study
refuted, and `MODEL` is a fitted or reference curve — never an observation. Read
across the figures, a garnet line always means "this looked like a finding and was
not one", which is the study's whole result.

**The visual problem this palette and the ceiling rule exist to solve:** on the
collected data almost every series is pinned at 1.000, so the bucket curves and
the overall curve coincide exactly and render as one line against the top of the
frame — visually identical to a broken plot. Unanimity is a measurement, so the
figures state it in words and draw 1.000 as an annotated ceiling the data rests
against, rather than leaving a reader to guess whether the other series are
missing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")           # no display in CI or over SSH
import matplotlib.pyplot as plt  # noqa: E402

# Ordinal ramp for horizon buckets: one hue, monotone light -> dark, adjacent
# steps >= 0.06 apart in L, light end clears the surface at 2.2:1.
BUCKET_RAMP = ["#7FBFB8", "#4A9F97", "#1F7E76", "#0A554F"]
# Categorical slots for distinct entities, in fixed semantic order. Aliased below;
# prefer the aliases at call sites so a figure says what it means.
SERIES = ["#00635D", "#8A2846", "#8A6A00", "#9AA3AE"]
MEASURED = SERIES[0]    # recorded data
FLAGGED = SERIES[1]     # the result this study refuted
THIRD = SERIES[2]       # a third category, where one is genuinely needed
MODEL = SERIES[3]       # a fit or reference curve — never an observation

INK = "#1B2430"
INK_SOFT = "#5A6472"
GRID = "#D9DCE0"
SURFACE = "#FAFAF8"
CEILING = "#C8CDD4"     # the 1.000 rule; lighter than GRID so it reads as a bound

# One family, resolved at import. The list ends at DejaVu Sans, which ships with
# matplotlib: CI has no network, so a figure must never depend on a downloadable
# face. Hierarchy comes from size and weight, not from a second family.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]

FIGSIZE = (7.2, 4.4)
DPI = 160


def _style(ax: Any, *, title: str, xlabel: str, ylabel: str, subtitle: str = "",
           title_pad: float = 22) -> None:
    """Recessive axes and grid; the data carries the emphasis.

    `title_pad` grows for a multi-line subtitle. Note the title is left-aligned,
    which matplotlib stores as a *separate* artist from the centre title — so it
    cannot be read back with `ax.get_title()` (that returns the empty centre one,
    and setting it again silently blanks the left title).
    """
    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=title_pad)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes,
                color=INK_SOFT, fontsize=8.5, va="bottom", ha="left")
    ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=9.5)
    ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=9.5)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)


def _legend(ax: Any, *, ncols: int = 2, below: bool = True, **kw: Any) -> None:
    """The one legend treatment, so five figures cannot drift apart."""
    if below:
        kw.setdefault("loc", "lower center")
        kw.setdefault("bbox_to_anchor", (0.5, -0.22))
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_SOFT, ncols=ncols,
              columnspacing=1.5, **kw)


def _ceiling(ax: Any, note: str, y: float = 1.0) -> None:
    """Draw 1.000 as a labelled bound rather than as the top of the frame.

    Series pinned at the ceiling coincide exactly and read as a single line — or
    as a bug. The rule plus `note` says how many series are sitting on it, which
    turns an apparently missing plot back into the measurement it is.
    """
    ax.axhline(y, color=CEILING, linewidth=1.2, zorder=1)
    ax.text(0.995, y, note, transform=ax.get_yaxis_transform(), color=INK_SOFT,
            fontsize=8, ha="right", va="bottom", clip_on=False)


def _save(fig: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _n_note(metrics: dict) -> str:
    """The sample size, on the figure — a preliminary chart must say so."""
    n = metrics.get("n_baseline_episodes") or metrics.get("n_episodes") or 0
    models = ", ".join(metrics.get("conditions", {}).get("agent_models", []) or ["unknown model"])
    return f"{n} baseline episodes · {models}"


# --------------------------------------------------------------------- pass^k


def pass_k_curve(metrics: dict, out_path: Path) -> Path | None:
    """pass^k against k, overall and per horizon bucket.

    The headline of the whole repo: the gap between pass^1 and pass^K is the
    accuracy-vs-reliability gap (tau-bench, 2406.12045).
    """
    curve = {int(k): v for k, v in (metrics.get("pass_k") or {}).items() if v is not None}
    if not curve:
        return None

    ks = sorted(curve)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    # Each bucket's K is independent, so a partially complete campaign gives the
    # buckets different curve lengths. Ticks come from the union or the axis
    # silently truncates the longer series.
    per_bucket = {int(b): {int(k): v for k, v in series.items() if v is not None}
                  for b, series in (metrics.get("pass_k_by_bucket") or {}).items()}
    per_bucket = {b: s for b, s in sorted(per_bucket.items()) if s}
    all_ks = sorted(set(ks) | {k for series in per_bucket.values() for k in series})

    for i, (bucket, series) in enumerate(per_bucket.items()):
        bks = sorted(series)
        colour = BUCKET_RAMP[min(i, len(BUCKET_RAMP) - 1)]
        ax.plot(bks, [series[k] for k in bks], color=colour, linewidth=2.0,
                marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=f"B={bucket}", zorder=2)

    # Diamond, not another circle: the overall curve can land exactly on a bucket
    # curve (it does at 16 episodes), and two identical markers at one point read
    # as one series.
    ax.plot(ks, [curve[k] for k in ks], color=INK, linewidth=2.4, marker="D",
            markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.4,
            label="all tasks", zorder=3)

    # Every series at 1.000 draws one line and hides five behind it. Say so.
    plotted = list(curve.values()) + [v for s in per_bucket.values() for v in s.values()]
    if plotted and all(v == 1.0 for v in plotted):
        n_series = len(per_bucket) + 1
        _ceiling(ax, f"1.000 — all {n_series} series coincide here; every task unanimous")

    first, last = curve[ks[0]], curve[ks[-1]]
    label = f"pass^{ks[0]} = {first:.2f}"
    if len(ks) > 1:
        label += f"  →  pass^{ks[-1]} = {last:.2f}  ({(last - first) * 100:+.0f} pts)"
    else:
        # A one-point "curve" is not a collapse measurement, and the figure has to
        # say so rather than let a lone dot imply a trend.
        label += "  (K=1 for at least one task — no curve yet)"
    ax.text(0.015, 0.04, label, transform=ax.transAxes, color=INK, fontsize=9,
            fontweight="bold", va="bottom")

    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(min(all_ks) - 0.15, max(all_ks) + 0.15)
    ax.set_xticks(all_ks)
    # Descriptive, not conclusory: at 16 preliminary episodes the buckets do not
    # all collapse, and a title asserting that they do would be the figure
    # arguing ahead of its data.
    _style(ax, title="pass^k by horizon bucket",
           subtitle=f"pass^k = probability all k independent runs of a task succeed · "
                    f"{_n_note(metrics)}",
           xlabel="k (independent runs required to all succeed)", ylabel="pass^k")
    _legend(ax, ncols=5)
    return _save(fig, out_path)


# -------------------------------------------------------------------- horizon


def horizon_decay(metrics: dict, out_path: Path) -> Path | None:
    """Observed s(B) against the fitted p_hat^B curve, log y.

    The *fit quality* is the finding here: 2604.11978 argues long-horizon decay is
    systematic and worse than i.i.d. compounding, so a bad fit is evidence and R^2
    is printed on the figure rather than buried.
    """
    horizon = metrics.get("horizon") or {}
    observed = {int(b): v for b, v in (horizon.get("s_by_bucket") or {}).items()
                if v is not None}
    fit = horizon.get("fit") or {}
    if not observed:
        return None

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    buckets = sorted(observed)
    positive = [b for b in buckets if observed[b] > 0]
    floored = [b for b in buckets if observed[b] == 0]

    if positive:
        ax.plot(positive, [observed[b] for b in positive], color=MEASURED, linewidth=2.0,
                marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.4,
                label="observed s(B)", zorder=3)
        for b in positive:
            ax.annotate(f"{observed[b]:.2f}", (b, observed[b]), textcoords="offset points",
                        xytext=(0, 10), color=INK, fontsize=8.5, ha="center")

    fit_note = ""
    p_hat = fit.get("p_hat")
    if p_hat and 0 < p_hat < 1 and fit.get("buckets"):
        fit_b = sorted(fit["buckets"])
        ax.plot(fit_b, [p_hat ** b for b in fit_b], color=MODEL, linewidth=2.0,
                linestyle="--", label="i.i.d. fit  p̂^B", zorder=2)
        r2 = fit.get("r_squared")
        fit_note = (f"p̂ = {p_hat:.3f}"
                    + (f"   H50 = {fit['h50']:.0f} steps" if fit.get("h50") else "")
                    + (f"   R² = {r2:.2f}" if r2 is not None else ""))
        if r2 is not None and r2 < 0:
            fit_note += "  — the i.i.d. model fits worse than a flat line"

    if floored:
        # A bucket at s(B)=0 has no logarithm and is excluded from the fit. Saying
        # so on the figure is the difference between "excluded" and "missing".
        fit_note += (("   ·   " if fit_note else "")
                     + f"floored at s(B)=0 and excluded: "
                       f"{', '.join(str(b) for b in floored)}")

    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xticks(buckets)
    ax.set_xticklabels([str(b) for b in buckets])
    # A log axis over a narrow range (0.75-1.0 here) renders a single 10^0 tick and
    # the reader loses the scale entirely, so the observed values become the ticks.
    yticks = sorted({round(v, 2) for v in observed.values() if v > 0} | {1.0})
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v:.2f}" for v in yticks])
    ax.minorticks_off()

    subtitle = f"s(B) = pass^1 within bucket B, log-log · {_n_note(metrics)}"
    if fit_note:
        subtitle += "\n" + fit_note
    _style(ax, title="Success against horizon length", subtitle=subtitle,
           xlabel="B (required tool steps)", ylabel="s(B)  [log]",
           title_pad=34 if fit_note else 22)      # room for the two-line subtitle
    _legend(ax)
    return _save(fig, out_path)


def spec_regime_horizon(metrics: dict, out_path: Path) -> Path | None:
    """s(B) under both task-specification regimes on one axis.

    This is the figure that separates the two explanations the goal-only arm
    admits. If its curve sits *below* the enumerated one but is equally flat, the
    cost of withholding the decomposition is a fixed planning tax and the `p^n`
    framing does not apply. If it *falls* with B, compounding is doing real work
    and the horizon claim has evidence. Both regimes require the same number of
    tool steps, so the gap is attributable to planning load, not horizon length.
    """
    regimes = metrics.get("spec_regimes") or {}
    series = [("enumerated", regimes.get("enumerated") or {}),
              ("goal-only", regimes.get("goal_only") or {})]
    if not all(arm.get("s_by_bucket") for _, arm in series):
        return None

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    all_buckets: set[int] = set()
    notes = []
    for idx, (label, arm) in enumerate(series):
        observed = {int(b): v for b, v in (arm["s_by_bucket"]).items() if v is not None}
        if not observed:
            continue
        all_buckets |= set(observed)
        buckets = sorted(observed)
        # The two regimes agree at 1.000 over most of the range, so a plain
        # overplot hides the enumerated line entirely and reads as missing data.
        # The wider dashed line underneath stays visible through the overlap.
        ax.plot(buckets, [observed[b] for b in buckets],
                color=MEASURED if idx == 0 else FLAGGED,
                linewidth=4.0 if idx == 0 else 2.0,
                linestyle="--" if idx == 0 else "-", alpha=0.55 if idx == 0 else 1.0,
                marker="o" if idx == 0 else "s", markersize=9 if idx == 0 else 7,
                markeredgecolor=SURFACE, markeredgewidth=1.4, label=f"{label}  s(B)",
                zorder=2 if idx == 0 else 3)
        for b in buckets:
            ax.annotate(f"{observed[b]:.2f}", (b, observed[b]),
                        textcoords="offset points", xytext=(0, 10), color=INK,
                        fontsize=8.5, ha="center")
        p_hat = arm.get("p_hat")
        if p_hat is not None:
            notes.append(f"{label}: p̂ = {p_hat:.3f}"
                         + (f", H50 = {arm['h50']:.0f}" if arm.get("h50") else ""))

    if not all_buckets:
        plt.close(fig)
        return None

    buckets = sorted(all_buckets)
    ax.set_xscale("log")
    ax.set_xticks(buckets)
    ax.set_xticklabels([str(b) for b in buckets])
    ax.minorticks_off()   # log minor ticks (6x10^0, 3x10^1) collide with the buckets
    ax.set_ylim(-0.05, 1.08)
    subtitle = (f"s(B) = pass^1 within bucket B · same tasks, seeds and checkers; "
                f"only the instruction's guidance differs\n" + "   ·   ".join(notes))
    _style(ax, title="Success against horizon, by task specification",
           subtitle=subtitle, xlabel="B (required tool steps)", ylabel="s(B)",
           title_pad=34)
    _legend(ax)
    return _save(fig, out_path)


def false_positive(metrics: dict, out_path: Path) -> Path | None:
    """The `pass^k` drop next to the `s(B)` curve that refutes it.

    This is the study's result, and it needs both panels to be a result at all.
    The goal-only arm's `pass^k` falls — read alone, that is a horizon collapse and
    the headline this repo set out to produce. Its `s(B)` is flat, and its worst
    bucket is the *shortest* one, which is the opposite of what compounding
    predicts: under `p^n` the long buckets fail first. So the drop is one brittle
    cell, not decay, and an evaluation reporting only `pass^k` would have published
    it as decay.

    Both series are recorded metrics from the same arm (`spec_regimes.goal_only`),
    so this stays inside the Phase-6 rule that figures read metrics.json only.
    """
    goal = (metrics.get("spec_regimes") or {}).get("goal_only") or {}
    curve = {int(k): v for k, v in (goal.get("pass_k") or {}).items() if v is not None}
    observed = {int(b): v for b, v in (goal.get("s_by_bucket") or {}).items()
                if v is not None}
    if len(curve) < 2 or len(observed) < 2:
        return None

    enumerated = (metrics.get("spec_regimes") or {}).get("enumerated") or {}
    baseline = {int(k): v for k, v in (enumerated.get("pass_k") or {}).items()
                if v is not None}

    # Height, not the y-axis, absorbs the empty space. Truncating to 0.9-1.0 would
    # make a 6-point drop look like a cliff -- the opposite of what this figure
    # says -- so the axis stays 0-1 and the figure gets shorter.
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)

    # ---- left: the drop
    ks = sorted(curve)
    if baseline:
        bks = sorted(baseline)
        axl.plot(bks, [baseline[k] for k in bks], color=MEASURED, linewidth=2.0,
                 marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.4,
                 label="enumerated", zorder=2)
    axl.plot(ks, [curve[k] for k in ks], color=FLAGGED, linewidth=2.6, marker="D",
             markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.4,
             label="goal-only", zorder=3)
    for k in ks:
        axl.annotate(f"{curve[k]:.3f}", (k, curve[k]), textcoords="offset points",
                     xytext=(0, -16), color=FLAGGED, fontsize=8.5, ha="center")
    first, last = curve[ks[0]], curve[ks[-1]]
    axl.text(0.03, 0.62, f"pass^{ks[0]} {first:.3f}  →  pass^{ks[-1]} {last:.3f}"
                         f"   ({(last - first) * 100:+.1f} pts)",
             transform=axl.transAxes, color=FLAGGED, fontsize=9.5, fontweight="bold")
    axl.set_xticks(ks)
    axl.set_xlim(min(ks) - 0.15, max(ks) + 0.15)
    _style(axl, title="", xlabel="k (independent runs required to all succeed)",
           ylabel="pass^k  /  s(B)")
    axl.set_title("Looks like a collapse", color=INK, fontsize=10.5,
                  fontweight="bold", loc="left", pad=10)
    if baseline:
        axl.annotate("enumerated", (max(bks), baseline[max(bks)]),
                     textcoords="offset points", xytext=(-4, 9), color=MEASURED,
                     fontsize=8.5, ha="right", fontweight="bold")
    axl.annotate("goal-only", (ks[-1], curve[ks[-1]]), textcoords="offset points",
                 xytext=(-4, -34), color=FLAGGED, fontsize=8.5, ha="right",
                 fontweight="bold")

    # ---- right: the refutation
    buckets = sorted(observed)
    axr.plot(buckets, [observed[b] for b in buckets], color=FLAGGED, linewidth=2.6,
             marker="D", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.4,
             label="goal-only  s(B)", zorder=3)
    for b in buckets:
        axr.annotate(f"{observed[b]:.3f}", (b, observed[b]), textcoords="offset points",
                     xytext=(0, -16), color=FLAGGED, fontsize=8.5, ha="center")
    worst = min(observed, key=lambda b: observed[b])
    if worst == min(buckets):
        # Worth naming: under p^n the *longest* horizon fails first. The shortest
        # one failing is the signature of a brittle task, not of compounding.
        axr.annotate("the only imperfect bucket\nis the shortest one — under p^n\nthe longest fails first",
                     (worst, observed[worst]), textcoords="offset points",
                     xytext=(16, -30), color=INK, fontsize=8.5, va="top",
                     arrowprops={"arrowstyle": "-", "color": CEILING, "linewidth": 1.2})
    axr.set_xscale("log")
    axr.set_xticks(buckets)
    axr.set_xticklabels([str(b) for b in buckets])
    axr.minorticks_off()
    _style(axr, title="", xlabel="B (required tool steps)", ylabel="")
    axr.set_title("Has no horizon signature", color=INK, fontsize=10.5,
                  fontweight="bold", loc="left", pad=10)
    # No legend and no ceiling rule on this figure: one series per panel on the
    # right, every point carries its own value, and the left panel's enumerated
    # line already draws the 1.000 reference.
    axl.set_ylim(-0.05, 1.08)

    p_hat, h50 = goal.get("p_hat"), goal.get("h50")
    note = ""
    if p_hat is not None:
        note = f"p̂ = {p_hat:.4f}" + (f", H50 = {h50:.0f} steps" if h50 else "")
    fig.suptitle("A pass^k drop with no horizon signature", color=INK, fontsize=12.5,
                 fontweight="bold", x=0.007, ha="left", y=1.16)
    fig.text(0.007, 1.045,
             "goal-only regime: same tasks, seeds and checkers — only the "
             "step-by-step decomposition is withheld"
             + (f" · {note}" if note else "") + f" · {_n_note(metrics)}",
             color=INK_SOFT, fontsize=8.5, ha="left")
    fig.subplots_adjust(wspace=0.08)
    return _save(fig, out_path)


# ------------------------------------------------------------ metric profile


PROFILE_SLOTS: list[tuple[str, str, tuple[str, ...]]] = [
    # (label, dimension, path into metrics.json)
    ("C_out", "Consistency", ("consistency", "C_out")),
    ("C_traj_d", "Consistency", ("consistency", "C_traj_d")),
    ("C_traj_s", "Consistency", ("consistency", "C_traj_s")),
    ("C_res", "Consistency", ("consistency", "C_res")),
    ("C_conf (diag.)", "Consistency", ("consistency", "C_conf")),
    ("P_brier", "Predictability", ("predictability", "P_brier")),
    ("P_cal (diag.)", "Predictability", ("predictability", "P_cal")),
    ("P_auroc (diag.)", "Predictability", ("predictability", "P_auroc")),
    ("R_prompt", "Robustness", ("robustness", "R_prompt")),
    ("R_fault", "Robustness", ("robustness", "R_fault")),
    ("R_struct", "Robustness", ("robustness", "R_struct")),
]

# No per-dimension colour. Three hues here would encode a grouping the layout
# already shows, and one of them would inevitably land on the palette's FLAGGED
# garnet, telling the reader a dimension is the refuted result. Dimension identity
# comes from the gap between groups and a label on each; every bar is the same
# MEASURED teal because every bar is the same kind of thing.
DIMENSION_ORDER = ["Consistency", "Predictability", "Robustness"]


def _dig(metrics: dict, path: tuple[str, ...]) -> Any:
    node: Any = metrics
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def metric_profile(metrics: dict, out_path: Path) -> Path | None:
    """The 12-slot profile as horizontal bars, grouped by dimension.

    **Deviation from CLAUDE.md, deliberate:** the spec asks for a radar of the
    dimensions. A radar cannot carry this data honestly. With three axes it
    degenerates (three spokes encode magnitude as an area whose shape depends on
    the arbitrary axis order), and a *null* slot has no position on a radial axis
    at all — it collapses the polygon toward the centre and reads as a score of
    zero. Since `R_Rob` is null until the perturbation arms run, the radar would
    show a low robustness score the harness never measured. Bars can say "not
    measured" in words, so bars it is.
    """
    rows = [(label, dim, _dig(metrics, path)) for label, dim, path in PROFILE_SLOTS]
    if all(value is None for _, _, value in rows):
        return None

    fig, ax = plt.subplots(figsize=(7.2, 5.2))

    # Lay the slots out top-down with a blank line between dimensions, so the
    # grouping is spatial rather than another colour the reader has to decode.
    positions: list[float] = []
    group_heads: list[tuple[str, float]] = []
    cursor = 0.0
    previous_dim = None
    for _, dim, _ in rows:
        if previous_dim is not None and dim != previous_dim:
            cursor += 1.0
        positions.append(cursor)
        if dim != previous_dim:
            group_heads.append((dim, cursor))
        cursor += 1.0
        previous_dim = dim
    top = cursor
    positions = [top - pos for pos in positions]        # first slot at the top
    group_heads = [(dim, top - pos) for dim, pos in group_heads]

    for pos, (label, _dim, value) in zip(positions, rows):
        if value is None:
            ax.text(0.012, pos, "not measured", color=INK_SOFT, fontsize=8.5,
                    va="center", style="italic")
            continue
        ax.barh(pos, value, height=0.62, color=MEASURED,
                edgecolor=SURFACE, linewidth=1.6, zorder=2)
        ax.annotate(f"{value:.3f}", (value, pos), textcoords="offset points",
                    xytext=(6, 0), color=INK, fontsize=8.5, va="center")

    for dim, pos in group_heads:
        ax.text(-0.012, pos + 0.72, dim, color=INK, fontsize=9, fontweight="bold",
                ha="right", va="center")

    ax.set_yticks(positions)
    ax.set_yticklabels([label for label, _, _ in rows])
    ax.set_ylim(-0.6, top + 1.1)
    ax.set_xlim(0, 1.14)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])

    dims = metrics.get("dimensions") or {}
    headline = "   ".join(
        f"{name} = " + ("null" if dims.get(name) is None else f"{dims[name]:.3f}")
        for name in ("R_Con", "R_Pred", "R_Rob")
    )
    overall = metrics.get("R")
    headline += "   ->   R = " + ("null" if overall is None else f"{overall:.3f}")

    _style(ax, title="Reliability metric profile", subtitle=f"{headline} · {_n_note(metrics)}",
           xlabel="score (1.0 = perfectly reliable)", ylabel="")
    ax.grid(axis="y", visible=False)
    # No legend: with one bar colour there is nothing to key, and the dimension
    # labels sit beside their own groups.
    return _save(fig, out_path)


# ------------------------------------------------------ intervention deltas


BEFORE_AFTER_SLOTS = [
    ("pass^1", "pass_1"),
    ("pass^K", "pass_k_max"),
    ("accuracy", "accuracy"),
    ("R_Con", "R_Con"),
    ("R_Pred", "R_Pred"),
]


def intervention_delta(comparison: dict | None, out_path: Path) -> Path | None:
    """Grouped control-vs-intervention bars over the [0,1] metrics.

    Only the unit-scaled metrics share this axis. H50 (steps) and the cost
    multiple are printed as text rather than plotted beside them: two scales on
    one y-axis is the single most misleading thing a chart can do, and "H50 rose
    from 12 to 30" next to "pass^1 rose from 0.4 to 0.5" would invite exactly
    that comparison.
    """
    if not comparison:
        return None
    before, after, delta = (comparison.get("control") or {}, comparison.get("intervention") or {},
                            comparison.get("delta") or {})
    rows = [(label, before.get(key), after.get(key)) for label, key in BEFORE_AFTER_SLOTS]
    rows = [r for r in rows if r[1] is not None or r[2] is not None]
    if not rows:
        return None

    fig, ax = plt.subplots(figsize=FIGSIZE)
    width = 0.36
    for i, (label, b, a) in enumerate(rows):
        if b is not None:
            ax.bar(i - width / 2, b, width=width, color=MODEL, edgecolor=SURFACE,
                   linewidth=1.6, zorder=2, label="control" if i == 0 else None)
            ax.annotate(f"{b:.2f}", (i - width / 2, b), textcoords="offset points",
                        xytext=(0, 4), color=INK, fontsize=8.5, ha="center")
        if a is not None:
            ax.bar(i + width / 2, a, width=width, color=MEASURED, edgecolor=SURFACE,
                   linewidth=1.6, zorder=2, label="intervention" if i == 0 else None)
            ax.annotate(f"{a:.2f}", (i + width / 2, a), textcoords="offset points",
                        xytext=(0, 4), color=INK, fontsize=8.5, ha="center")
        # The signed change, coloured by its own sign. A grouped bar pair leaves the
        # direction of a small change to the eye, and this intervention *loses* on
        # most slots -- a reader must not have to measure two bar tops to see that.
        if b is not None and a is not None:
            change = a - b
            colour = INK_SOFT if change == 0 else (FLAGGED if change < 0 else MEASURED)
            ax.annotate(f"{change * 100:+.1f}", (i, max(a, b)),
                        textcoords="offset points", xytext=(0, 20),
                        color=colour, fontsize=9, fontweight="bold", ha="center")

    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([label for label, _, _ in rows])
    ax.set_ylim(0, 1.22)     # headroom for the signed-change labels

    notes = []
    if delta.get("h50") is not None:
        notes.append(f"ΔH50 = {delta['h50']:+.0f} steps")
    if delta.get("cost_multiple_tokens") is not None:
        notes.append(f"cost = {delta['cost_multiple_tokens']:.2f}x tokens")
    if after.get("mean_rollbacks") is not None:
        notes.append(f"{after['mean_rollbacks']:.1f} rollbacks/episode")
    subtitle = (f"paired on {comparison.get('n_paired_cells', 0)} (task, k, temperature, "
                f"perturbation) cells · labels are points of change, intervention - control"
                + (" · " + "   ".join(notes) if notes else ""))

    _style(ax, title="Checkpoint + verifier-gated rollback: before / after",
           subtitle=subtitle, xlabel="", ylabel="score")
    ax.grid(axis="x", visible=False)
    _legend(ax)
    return _save(fig, out_path)


# ------------------------------------------------------------------- driver


def render_all(metrics: dict, out_dir: Path) -> dict[str, Path | None]:
    """Render every figure the data supports. Unsupported figures are None."""
    return {
        "pass_k_curve": pass_k_curve(metrics, out_dir / "pass_k_curve.png"),
        "horizon_decay": horizon_decay(metrics, out_dir / "horizon_decay.png"),
        "spec_regime_horizon": spec_regime_horizon(
            metrics, out_dir / "spec_regime_horizon.png"),
        "false_positive": false_positive(metrics, out_dir / "false_positive.png"),
        "metric_profile": metric_profile(metrics, out_dir / "metric_profile.png"),
        "intervention_delta": intervention_delta(
            metrics.get("intervention"), out_dir / "intervention_delta.png"),
    }


def render_from_file(metrics_path: Path, out_dir: Path) -> dict[str, Path | None]:
    return render_all(json.loads(metrics_path.read_text()), out_dir)
