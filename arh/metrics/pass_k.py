"""pass^k — the tau-bench unbiased estimator.

    pass^k = (1/T) * sum_t  C(c_t, k) / C(K, k)

where `c_t` is the number of successes for task t out of K runs, and the term is
0 when c_t < k. This is the probability that *all* of k runs drawn without
replacement from a task's K runs succeed — not the probability of at least one,
which is what pass@k measures. The gap between pass^1 and pass^K is the headline
reliability collapse.
"""

from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Iterable, Sequence

from arh.runner.record import EpisodeRecord


def successes_by_task(records: Iterable[EpisodeRecord]) -> dict[str, list[bool]]:
    """Outcome lists keyed by task, ordered by k_index for reproducibility."""
    grouped: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    for r in records:
        grouped[r.task_id].append((r.k_index, r.success))
    return {t: [s for _, s in sorted(v)] for t, v in grouped.items()}


def pass_hat_k(outcomes: Sequence[Sequence[bool]], k: int) -> float:
    """pass^k over a collection of per-task outcome lists.

    Each task may contribute a different K (a campaign can be partially
    complete); a task with fewer than k runs cannot support the estimator and is
    excluded rather than counted as a failure.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    terms = []
    for runs in outcomes:
        K = len(runs)
        if K < k:
            continue                      # not enough evidence, not a zero
        c_t = sum(bool(y) for y in runs)
        terms.append(comb(c_t, k) / comb(K, k) if c_t >= k else 0.0)
    return sum(terms) / len(terms) if terms else float("nan")


def pass_k_curve(records: Iterable[EpisodeRecord], k_max: int | None = None) -> dict[int, float]:
    """The full k = 1..K curve. Headline is curve[1] vs curve[K]."""
    outcomes = list(successes_by_task(records).values())
    if not outcomes:
        return {}
    K = min(len(o) for o in outcomes)
    upper = K if k_max is None else min(k_max, K)
    return {k: pass_hat_k(outcomes, k) for k in range(1, upper + 1)}


def pass_k_curve_by_bucket(records: Iterable[EpisodeRecord],
                           k_max: int | None = None) -> dict[int, dict[int, float]]:
    """One pass^k curve per horizon bucket.

    The overall curve shows *that* reliability collapses; splitting it by bucket
    shows the collapse steepening with horizon, which is the actual claim
    (2603.29231). Each bucket's K is computed independently — a partially complete
    campaign has more runs at B=5 than at B=40, and forcing a common K would
    discard the short-bucket evidence.
    """
    by_bucket: dict[int, list[EpisodeRecord]] = defaultdict(list)
    for r in records:
        by_bucket[r.bucket].append(r)
    return {bucket: pass_k_curve(rs, k_max) for bucket, rs in sorted(by_bucket.items())}


def pass_1_by_bucket(records: Iterable[EpisodeRecord]) -> dict[int, float]:
    """s(B): pass^1 within each horizon bucket — the input to the p-hat fit."""
    by_bucket: dict[int, list[EpisodeRecord]] = defaultdict(list)
    for r in records:
        by_bucket[r.bucket].append(r)
    return {
        bucket: pass_hat_k(list(successes_by_task(rs).values()), 1)
        for bucket, rs in sorted(by_bucket.items())
    }
