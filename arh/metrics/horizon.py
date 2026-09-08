"""Horizon decay: the fitted per-step success rate and the step half-life.

Fits `log s(B) = B * log p_hat` — least squares through the origin on the log
scale, over buckets with s(B) > 0 — then reports:

    p_hat  effective per-step success probability
    H50    = ln(0.5) / ln(p_hat), the horizon at which success halves

The quality of the fit is itself a finding. arXiv:2604.11978 argues degradation
is systematic and non-additive, i.e. *worse* than the i.i.d. `p^n` model; a poor
fit is evidence for that, so residuals are reported rather than hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class HorizonFit:
    p_hat: float | None                      # None when the fit is not identifiable
    h50: float | None
    buckets: list[int] = field(default_factory=list)
    observed: list[float] = field(default_factory=list)
    predicted: list[float] = field(default_factory=list)
    r_squared: float | None = None
    excluded_buckets: list[int] = field(default_factory=list)   # s(B) == 0, log undefined

    def as_dict(self) -> dict:
        return {
            "p_hat": self.p_hat,
            "h50": self.h50,
            "buckets": self.buckets,
            "observed": self.observed,
            "predicted": self.predicted,
            "r_squared": self.r_squared,
            "excluded_buckets": self.excluded_buckets,
        }


def fit_horizon(s_by_bucket: dict[int, float]) -> HorizonFit:
    """Least-squares fit of log s(B) = B log p through the origin.

    Slope through the origin is sum(B_i * y_i) / sum(B_i^2) with y = log s.
    Buckets with s(B) == 0 have no logarithm and are excluded and reported —
    a floored bucket is information, not a data point to silently drop.
    """
    usable = {b: s for b, s in sorted(s_by_bucket.items())
              if s is not None and not math.isnan(s) and s > 0.0}
    excluded = [b for b, s in sorted(s_by_bucket.items())
                if s is not None and not math.isnan(s) and s <= 0.0]

    if not usable:
        return HorizonFit(p_hat=None, h50=None, excluded_buckets=excluded)

    buckets = list(usable)
    ys = [math.log(usable[b]) for b in buckets]
    denom = sum(b * b for b in buckets)
    if denom == 0:
        return HorizonFit(p_hat=None, h50=None, buckets=buckets,
                          observed=[usable[b] for b in buckets], excluded_buckets=excluded)

    log_p = sum(b * y for b, y in zip(buckets, ys)) / denom
    p_hat = math.exp(log_p)
    # p_hat == 1 means no decay was observed; the half-life is then undefined
    h50 = math.log(0.5) / log_p if log_p < 0 else None

    predicted = [p_hat ** b for b in buckets]
    mean_y = sum(ys) / len(ys)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - b * log_p) ** 2 for b, y in zip(buckets, ys))
    r_squared = (1 - ss_res / ss_tot) if ss_tot > 0 else None

    return HorizonFit(
        p_hat=p_hat, h50=h50, buckets=buckets,
        observed=[usable[b] for b in buckets], predicted=predicted,
        r_squared=r_squared, excluded_buckets=excluded,
    )


def variance_by_bucket(p_hat_by_task: dict[str, tuple[int, float]]) -> dict[int, float]:
    """Variance of per-task success rate within each bucket.

    The cheap VAF-style trend from arXiv:2603.29231: does run-to-run variance
    amplify as the horizon grows, or only the mean fall?
    """
    grouped: dict[int, list[float]] = {}
    for bucket, p in p_hat_by_task.values():
        grouped.setdefault(bucket, []).append(p)
    out = {}
    for bucket, ps in sorted(grouped.items()):
        if len(ps) < 2:
            out[bucket] = 0.0
            continue
        mean = sum(ps) / len(ps)
        out[bucket] = sum((p - mean) ** 2 for p in ps) / (len(ps) - 1)
    return out
