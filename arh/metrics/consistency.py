"""Consistency dimension.

    R_Con = (1/3) C_out + (1/3) (C_traj_d + C_traj_s)/2 + (1/3) C_res

C_conf is computed and reported but excluded from R_Con, matching HAL.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable, Sequence

from arh.runner.record import EpisodeRecord

EPSILON = 1e-9


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _cv(values: Sequence[float]) -> float | None:
    """Coefficient of variation, sigma/mu. None when undefined (mu == 0 or n < 2)."""
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    if mean == 0:
        return 0.0 if all(v == 0 for v in vals) else None
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return math.sqrt(var) / abs(mean)


# --------------------------------------------------------------------- C_out


def c_out_task(outcomes: Sequence[bool]) -> float | None:
    """Per-task outcome consistency, per HAL's published formula.

        p_t = c_t/K
        C_out,t = 1 - p_t(1 - p_t)/0.25 = (2 p_t - 1)^2

    The Bernoulli variance `p(1-p)` is normalised by its **maximum**, 0.25 — not
    by itself. So the score is graded and depends only on p_t: 1 when every run
    agrees, 0 at p_t = 0.5, and 0.25 at p_t = 0.75 or 0.25. No clipping or epsilon
    is needed; the expression is already in [0, 1].

    **This corrects the formula given in CLAUDE.md**, which specified
    `clip(1 - sigma^2/(p(1-p) + eps), 0, 1)` with sigma^2 the sample variance.
    That is a different quantity and it degenerates: for binary outcomes
    `sum (y-p)^2 == K p(1-p)` exactly, so the ratio is always `K/(K-1) > 1`
    whenever `0 < p < 1`, and the clip floors every non-unanimous task at 0 —
    a unanimity indicator rather than a graded score. PROGRESS.md flagged the
    discrepancy as needing a check against the source; the source
    (hal.cs.princeton.edu/reliability/methodology) gives the formula above.

    `K < 2` returns None rather than a score. The expression alone would yield 1.0
    for a single run, since p_t is then necessarily 0 or 1 — claiming perfect
    consistency from one observation. That matters concretely for a partially
    complete campaign, where some tasks still have K=1.
    """
    K = len(outcomes)
    if K < 2:
        return None
    p_t = sum(bool(y) for y in outcomes) / K
    return (2.0 * p_t - 1.0) ** 2


def c_out(by_task: dict[str, list[bool]]) -> float | None:
    scores = [s for s in (c_out_task(v) for v in by_task.values()) if s is not None]
    return sum(scores) / len(scores) if scores else None


# --------------------------------------------------- C_traj_d (action distribution)


def js_distance(a: Sequence[str], b: Sequence[str]) -> float:
    """Jensen-Shannon distance between two action-frequency distributions.

    sqrt of the JS divergence computed with log base 2, so the result is in
    [0, 1]: 0 for identical action mixes, 1 for disjoint ones.
    """
    ca, cb = Counter(a), Counter(b)
    na, nb = sum(ca.values()), sum(cb.values())
    if na == 0 or nb == 0:
        return 1.0 if na != nb else 0.0
    divergence = 0.0
    for key in set(ca) | set(cb):
        p, q = ca[key] / na, cb[key] / nb
        m = 0.5 * (p + q)
        if p > 0:
            divergence += 0.5 * p * math.log2(p / m)
        if q > 0:
            divergence += 0.5 * q * math.log2(q / m)
    return math.sqrt(max(0.0, divergence))


def c_traj_d(successful_sequences: dict[str, list[list[str]]]) -> float | None:
    """1 - mean JS distance over pairs of successful runs of the same task."""
    distances = [
        js_distance(x, y)
        for seqs in successful_sequences.values()
        for x, y in combinations(seqs, 2)
    ]
    return 1.0 - sum(distances) / len(distances) if distances else None


# --------------------------------------------------- C_traj_s (action sequence)


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """Edit distance over token sequences (tool names, not characters)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,           # deletion
                current[j - 1] + 1,        # insertion
                previous[j - 1] + (ca != cb),   # substitution
            ))
        previous = current
    return previous[-1]


def sequence_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein(a, b) / longest


def c_traj_s(successful_sequences: dict[str, list[list[str]]]) -> float | None:
    scores = [
        sequence_similarity(x, y)
        for seqs in successful_sequences.values()
        for x, y in combinations(seqs, 2)
    ]
    return sum(scores) / len(scores) if scores else None


# --------------------------------------------------------------------- C_res

RESOURCES = ("cost_usd", "wall_time_s", "api_calls", "n_actions", "error_count")


def c_res(records_by_task: dict[str, list[EpisodeRecord]]) -> float | None:
    """exp(-mean CV) across cost, wall time, api_calls, n_actions, error_count.

    A resource that is unpriced (cost_usd is None) or constant-zero contributes
    no CV rather than a fabricated one.
    """
    cvs: list[float] = []
    for records in records_by_task.values():
        for field in RESOURCES:
            values = [getattr(r, field) for r in records]
            cv = _cv([v for v in values if v is not None])
            if cv is not None:
                cvs.append(cv)
    if not cvs:
        return None
    return math.exp(-sum(cvs) / len(cvs))


# --------------------------------------------------------------------- C_conf


def c_conf(records_by_task: dict[str, list[EpisodeRecord]]) -> float | None:
    """exp(-CV(confidence)). Reported as a diagnostic; excluded from R_Con."""
    cvs = []
    for records in records_by_task.values():
        cv = _cv([r.confidence for r in records if r.confidence is not None])
        if cv is not None:
            cvs.append(cv)
    if not cvs:
        return None
    return math.exp(-sum(cvs) / len(cvs))


# --------------------------------------------------------------------- dimension


def consistency_profile(records: Iterable[EpisodeRecord]) -> dict:
    """Every consistency slot plus the aggregated R_Con."""
    records = list(records)
    by_task: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for r in records:
        by_task[r.task_id].append(r)

    outcomes = {t: [r.success for r in sorted(rs, key=lambda r: r.k_index)]
                for t, rs in by_task.items()}
    successful = {t: [r.tool_sequence for r in rs if r.success]
                  for t, rs in by_task.items()}
    successful = {t: seqs for t, seqs in successful.items() if len(seqs) >= 2}

    out, traj_d, traj_s, res = (
        c_out(outcomes), c_traj_d(successful), c_traj_s(successful), c_res(by_task)
    )

    parts, weights = [], []
    if out is not None:
        parts.append(out); weights.append(1 / 3)
    traj = [v for v in (traj_d, traj_s) if v is not None]
    if traj:
        parts.append(sum(traj) / len(traj)); weights.append(1 / 3)
    if res is not None:
        parts.append(res); weights.append(1 / 3)

    r_con = (sum(p * w for p, w in zip(parts, weights)) / sum(weights)) if parts else None

    return {
        "C_out": out,
        "C_traj_d": traj_d,
        "C_traj_s": traj_s,
        "C_res": res,
        "C_conf": c_conf(by_task),      # diagnostic only, excluded from R_Con
        "R_Con": r_con,
    }
