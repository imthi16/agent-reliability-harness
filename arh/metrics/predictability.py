"""Predictability dimension: does the agent know when it has failed?

    R_Pred = P_brier = 1 - (1/N) sum (c_i - y_i)^2

Diagnostics, reported but not aggregated:
    P_cal   = 1 - ECE, 10 equal-width confidence bins
    P_auroc via Mann-Whitney U: (concordant + 0.5 ties) / (n+ * n-)

Episodes without a parsed confidence are excluded, never defaulted — a
substituted 0.5 would manufacture calibration that was not measured.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from arh.runner.record import EpisodeRecord

N_BINS = 10


def _pairs(records: Iterable[EpisodeRecord]) -> list[tuple[float, int]]:
    return [(r.confidence, int(r.success)) for r in records if r.confidence is not None]


def brier_score(pairs: Sequence[tuple[float, int]]) -> float | None:
    """P_brier = 1 - mean squared error of confidence against outcome."""
    if not pairs:
        return None
    return 1.0 - sum((c - y) ** 2 for c, y in pairs) / len(pairs)


def expected_calibration_error(pairs: Sequence[tuple[float, int]],
                               n_bins: int = N_BINS) -> float | None:
    """ECE over equal-width bins: sum_b (|B_b|/N) * |acc_b - conf_b|."""
    if not pairs:
        return None
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for c, y in pairs:
        idx = min(int(c * n_bins), n_bins - 1)   # c == 1.0 belongs in the last bin
        bins[idx].append((c, y))
    total = len(pairs)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        acc = sum(y for _, y in bucket) / len(bucket)
        conf = sum(c for c, _ in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(acc - conf)
    return ece


def auroc(pairs: Sequence[tuple[float, int]]) -> float | None:
    """Mann-Whitney U form: (concordant + 0.5 * ties) / (n_pos * n_neg).

    Undefined when every episode shares one outcome — there is nothing to
    discriminate, which is a real and common state early in a campaign.
    """
    pos = [c for c, y in pairs if y == 1]
    neg = [c for c, y in pairs if y == 0]
    if not pos or not neg:
        return None
    concordant = ties = 0
    for p in pos:
        for n in neg:
            if p > n:
                concordant += 1
            elif p == n:
                ties += 1
    return (concordant + 0.5 * ties) / (len(pos) * len(neg))


def predictability_profile(records: Iterable[EpisodeRecord]) -> dict:
    pairs = _pairs(records)
    ece = expected_calibration_error(pairs)
    brier = brier_score(pairs)
    return {
        "P_brier": brier,
        "P_cal": None if ece is None else 1.0 - ece,
        "P_auroc": auroc(pairs),
        "n_scored": len(pairs),
        "n_unscored": sum(1 for r in records if r.confidence is None),
        "R_Pred": brier,
    }
