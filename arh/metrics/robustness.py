"""Robustness dimension: accuracy retained under controlled perturbation.

    R_x = clip(Acc_perturbed / Acc_baseline, 0, 1)
    R_Rob = mean(R_prompt, R_fault [, R_struct])

Each ratio is computed over the *same tasks and seeds* in both arms. Comparing
a perturbed arm against a baseline that covered different tasks would measure
task difficulty, not robustness, so the comparison is restricted to the
intersection and the excluded episodes are reported.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from arh.runner.record import EpisodeRecord

PERTURBATIONS = {"prompt": "R_prompt", "fault": "R_fault", "struct": "R_struct"}


def _accuracy(records: Iterable[EpisodeRecord]) -> float | None:
    records = list(records)
    return sum(r.success for r in records) / len(records) if records else None


def robustness_ratio(baseline: list[EpisodeRecord],
                     perturbed: list[EpisodeRecord]) -> dict:
    """Paired accuracy ratio over the tasks present in both arms."""
    shared = {r.task_id for r in baseline} & {r.task_id for r in perturbed}
    base = [r for r in baseline if r.task_id in shared]
    pert = [r for r in perturbed if r.task_id in shared]

    acc_base, acc_pert = _accuracy(base), _accuracy(pert)
    if acc_base is None or acc_pert is None:
        return {"ratio": None, "acc_baseline": acc_base, "acc_perturbed": acc_pert,
                "n_tasks": len(shared), "n_baseline": len(base), "n_perturbed": len(pert)}
    if acc_base == 0:
        # Undefined, not 0: a baseline that never succeeded cannot be degraded.
        ratio = None
    else:
        ratio = max(0.0, min(1.0, acc_pert / acc_base))
    return {"ratio": ratio, "acc_baseline": acc_base, "acc_perturbed": acc_pert,
            "n_tasks": len(shared), "n_baseline": len(base), "n_perturbed": len(pert)}


def robustness_profile(records: Iterable[EpisodeRecord], *,
                       intervention: bool = False) -> dict:
    """Robustness for one arm. Arms are never mixed.

    The arm filter is applied here rather than trusted to the caller: an
    intervention episode landing in the `none` bucket would inflate the baseline
    accuracy that every ratio divides by, and the resulting R_Rob would look
    ordinary while being wrong.
    """
    by_pert: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for r in records:
        if r.intervention is intervention:
            by_pert[r.perturbation].append(r)

    baseline = by_pert.get("none", [])
    profile: dict = {}
    ratios = []
    for pert, name in PERTURBATIONS.items():
        arm = by_pert.get(pert, [])
        if not arm:
            profile[name] = None
            profile[f"{name}_detail"] = None
            continue
        detail = robustness_ratio(baseline, arm)
        profile[name] = detail["ratio"]
        profile[f"{name}_detail"] = detail
        if detail["ratio"] is not None:
            ratios.append(detail["ratio"])

    profile["R_Rob"] = sum(ratios) / len(ratios) if ratios else None
    return profile
