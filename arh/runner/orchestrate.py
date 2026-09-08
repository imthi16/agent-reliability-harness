"""Campaign orchestration: K runs x tasks x conditions, resumable and quota-aware.

Two invariants drive the design.

1. **A harness failure is never recorded as an agent outcome.** An episode that
   died on a quota or transport error tells us nothing about reliability; if it
   were written to the dataset as `success=False` it would depress pass^k and
   the horizon fit with failures the agent did not cause. Such episodes are
   discarded and the campaign stops.

2. **Progress is durable.** Free-tier quota is exhausted long before a campaign
   completes, so "run until quota runs out, resume tomorrow" is the normal path,
   not an error path. Completed episode ids are read back from the JSONL, so a
   resumed run re-spends nothing.
"""

from __future__ import annotations

import itertools
import os
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from arh.agent.keys import get_rotator
from arh.agent.models import make_model
from arh.config import OBSERVED_CALL_MULTIPLIER, PLANS, get_settings
from arh.runner.episode import episode_id, run_episode
from arh.runner.record import EpisodeRecord, EpisodeWriter, read_records
from arh.tasks import select_tasks
from arh.tasks.schema import Task

QUOTA_MARKERS = ("RESOURCE_EXHAUSTED", "429", "quota", "rate limit")


def is_quota_error(detail: str | None) -> bool:
    """Distinguish 'we ran out of allowance' from 'the agent failed'."""
    if not detail:
        return False
    lowered = detail.lower()
    return any(marker.lower() in lowered for marker in QUOTA_MARKERS)


# A 429 does not say which pool ran out, and the two pools have opposite remedies.
# Per-day means "come back after the midnight-Pacific reset" — the normal path, and
# what the schedule is built around. Per-minute means the rate limiter is mis-tuned
# and `MAX_PROVIDER_RETRIES` was burned through: the sitting stopped with the day's
# 500 still largely unspent, and re-running would stop again the same way.
#
# `QUOTA_MARKERS` matches both identically, so every "stopped on daily quota" line
# in the campaign log is an assumption rather than an observation. A mis-paced
# campaign therefore looks exactly like a healthy quota-bound one — the same exit 3,
# the same message — while collecting a fraction of what the day allowed. This repo
# has already lost time to one automation that reported healthy and collected
# nothing (see PROGRESS.md, the timezone entry); that failure was invisible for the
# same reason, a conclusion logged without the evidence behind it.
_SCOPE_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Checked before per-minute: the observed daily quotaId is
    # `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, so a naive substring
    # scan for "perminute" must not win on a string that already said "PerDay".
    ("per_day", ("perday", "per_day", "requests_per_day", "-rpd")),
    ("per_minute", ("perminute", "per_minute", "requests_per_minute", "-rpm")),
)


def quota_scope(detail: str | None) -> str:
    """Which pool a 429 names: 'per_day', 'per_minute', or 'unspecified'.

    'unspecified' is a real and expected answer, not a fallback bug: the observed
    per-minute error names `generate_content_free_tier_requests` with no interval
    in the id at all. Returning it honestly is the point — the caller then reports
    the raw provider text instead of asserting a pool it cannot see.
    """
    if not detail:
        return "unspecified"
    lowered = detail.lower()
    for scope, markers in _SCOPE_MARKERS:
        if any(marker in lowered for marker in markers):
            return scope
    return "unspecified"


class CampaignLocked(RuntimeError):
    """Another campaign already owns this output file."""


@contextmanager
def campaign_lock(out_path: Path):
    """Exclusive lock on a campaign's sink.

    Two processes writing one JSONL each snapshot the completed set at start and
    then redo each other's work — observed in practice, and the duplicates it
    produces would be double-counted by pass^k.
    """
    lock = out_path.with_suffix(out_path.suffix + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise CampaignLocked(
            f"{lock} exists — another campaign is running. "
            f"If none is, delete the lock file."
        ) from None
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


@dataclass(frozen=True)
class WorkItem:
    task: Task
    k_index: int
    temperature: float
    perturbation: str = "none"
    wording_index: int = 0
    intervention: bool = False
    intervention_variant: str = "pruned"

    @property
    def episode_id(self) -> str:
        return episode_id(self.task, self.k_index, self.temperature,
                          self.perturbation, intervention=self.intervention,
                          intervention_variant=self.intervention_variant)

    @property
    def est_calls(self) -> int:
        """Model calls if the agent walks the canonical path: actions + answer + confidence."""
        return self.task.bucket + 2


def plan_campaign(config: str, *, perturbations: tuple[str, ...] = ("none",),
                  intervention: bool = False,
                  intervention_variant: str = "pruned") -> list[WorkItem]:
    """Every episode a named config implies, in a stable order.

    `intervention=True` plans the treated arm over the *same* tasks, seeds, K and
    temperatures as the control, which is what makes the two arms pairable in
    `metrics.aggregate.compare_arms`.
    """
    plan = PLANS[config]
    items: list[WorkItem] = []
    for task, k, temp, pert in itertools.product(
        select_tasks(config), range(plan.k_runs), plan.temperatures, perturbations
    ):
        # R_prompt cycles the three committed paraphrases across the K repeats
        wording = (k % 3) + 1 if pert == "prompt" else 0
        items.append(WorkItem(task, k, temp, pert, wording, intervention,
                              intervention_variant))
    return items


@dataclass
class AttemptTally:
    """Discarded attempts on one work item — count, wall clock, calls, causes.

    Wall clock is the field that matters: an attempt discarded at a b40 deadline
    costs ~33 minutes of a sitting's window and leaves no episode behind, so a
    handful of them can consume a whole afternoon with the record showing only a
    gap. `causes` keeps the provider's own text so the gap can be attributed to a
    pool that drained rather than to a guess.
    """

    count: int = 0
    wall_s: float = 0.0
    calls: int = 0
    causes: list[str] = field(default_factory=list)


@dataclass
class CampaignResult:
    completed: int = 0
    skipped: int = 0
    succeeded: int = 0
    calls_made: int = 0
    cost_usd: float = 0.0
    stopped_on_quota: bool = False
    # The 429 that ended the sitting, kept verbatim. Without it the log records a
    # conclusion ("daily quota exhausted") whose evidence was thrown away, so a
    # per-minute pacing fault is indistinguishable from the routine daily stop.
    quota_detail: str | None = None
    quota_scope: str | None = None
    # Times a drained per-day pool was swapped for another key's. Reported so a
    # sitting that ran on two pools is distinguishable from one that got lucky.
    key_rotations: int = 0
    remaining: int = 0
    # Harness-caused episodes that were dropped rather than scored. Counted and
    # surfaced because a silent discard is how a systematic defect hides: a bug
    # that only crashes long or floundering episodes would quietly remove exactly
    # those from the dataset and improve every metric.
    discarded: int = 0
    discard_reasons: list[str] = field(default_factory=list)
    # Attempts that produced no record at all: a quota-failed attempt retried
    # after rotation, a non-quota provider error, and the attempt whose 429 ends
    # the sitting. Distinct from `discarded`, which counts only the middle case —
    # the episodes dropped while the campaign kept going.
    #
    # Tracked per work item, and in wall clock, because this is a sitting's
    # invisible spend. On 2026-07-30 a sitting recorded nothing for 2h13m —
    # roughly half its window — and the cause could not be established
    # afterwards from anything on disk, because a discarded attempt is never
    # written. A bare count would not have answered it either: the question is
    # "where did the wall clock go?", and only per-item wall time answers that.
    attempts: dict[str, AttemptTally] = field(default_factory=dict)

    @property
    def attempts_discarded(self) -> int:
        return sum(t.count for t in self.attempts.values())

    @property
    def attempts_wall_s(self) -> float:
        return sum(t.wall_s for t in self.attempts.values())

    @property
    def attempts_calls(self) -> int:
        return sum(t.calls for t in self.attempts.values())
    # Timeouts ARE recorded as agent failures (per CLAUDE.md), but their cause is
    # ambiguous between a slow provider and a floundering agent, so they are
    # counted separately and reported instead of vanishing into pass^k.
    timeouts: int = 0
    timeout_episodes: list[str] = field(default_factory=list)
    stopped_on_budget: bool = False
    cost_before: float = 0.0        # notional cost already recorded before this sitting

    @property
    def done(self) -> bool:
        return self.remaining == 0


def _note_attempt(result: CampaignResult, episode_id: str,
                  record: EpisodeRecord, cause: str) -> None:
    """Record one attempt that produced no episode, against its work item."""
    tally = result.attempts.setdefault(episode_id, AttemptTally())
    tally.count += 1
    tally.wall_s += record.wall_time_s
    tally.calls += record.api_calls
    tally.causes.append(cause)


def run_campaign(
    config: str,
    out_path: Path,
    *,
    perturbations: tuple[str, ...] = ("none",),
    max_episodes: int | None = None,
    on_episode: Callable[[EpisodeRecord], None] | None = None,
    intervention: bool = False,
    intervention_variant: str = "pruned",
    use_verifier_model: bool = False,
) -> CampaignResult:
    """Run (or resume) a campaign, stopping cleanly when quota is exhausted.

    `max_episodes` bounds a single sitting; the rest resume on the next call.
    """
    settings = get_settings()
    writer = EpisodeWriter(out_path)

    with campaign_lock(out_path):
        return _run_locked(config, writer, out_path, perturbations, max_episodes,
                           on_episode, settings, intervention, use_verifier_model,
                           intervention_variant)


def _run_locked(config, writer, out_path, perturbations, max_episodes, on_episode,
                settings, intervention=False, use_verifier_model=False,
                intervention_variant="pruned") -> CampaignResult:
    done_ids = writer.completed_ids()
    items = plan_campaign(config, perturbations=perturbations, intervention=intervention,
                          intervention_variant=intervention_variant)
    pending = [w for w in items if w.episode_id not in done_ids]
    result = CampaignResult(skipped=len(items) - len(pending), remaining=len(pending))

    # The cap is documented as "per campaign", so it has to count what the campaign
    # already spent, not just this sitting. Resetting per sitting made it unable to
    # do its documented job: the smoke study is ~$8 notional against a $5 cap, yet
    # no single ~$0.5 sitting would ever trip it.
    budget = settings.arh_budget_usd
    result.cost_before = campaign_cost_usd(out_path)
    # Built once, not per episode: the verifier shares the process-wide rate
    # limiter, and its calls come out of the same provider quota as the agent's.
    verifier = make_model(0.0, role="verifier") if (intervention and use_verifier_model) else None

    rotator = get_rotator(settings.arh_provider)

    for item in pending[:max_episodes] if max_episodes else pending:
        while True:
            record = run_episode(
                item.task,
                make_model(item.temperature),
                k_index=item.k_index,
                temperature=item.temperature,
                perturbation=item.perturbation,
                wording_index=item.wording_index,
                intervention=item.intervention,
                intervention_variant=item.intervention_variant,
                verifier_model=verifier,
            )
            # Rotate onto the next credential and retry *this same item*, because
            # the quota-failed episode was discarded and never written. `continue`
            # would skip it, leaving a hole the next sitting has to find.
            #
            # Only for per_day: a per-minute 429 is this process pacing itself too
            # fast, which every key shares, so rotating would burn the whole key
            # list against a fault that no key can escape.
            if (record.failure_mode == "provider_error"
                    and is_quota_error(record.error_detail)
                    and quota_scope(record.error_detail) == "per_day"
                    and rotator.advance()):
                # Counted before the retry: this attempt spent wall clock and
                # calls and will never be written, so without this it is exactly
                # the invisible spend described on CampaignResult.attempts.
                _note_attempt(result, item.episode_id, record,
                              f"quota (per_day), rotated to {rotator.label()}")
                result.key_rotations = rotator.n_rotations
                # Rebuilt because it captured the previous key at construction; the
                # agent model is rebuilt per episode already.
                if verifier is not None:
                    verifier = make_model(0.0, role="verifier")
                continue
            break

        if record.failure_mode == "provider_error":
            if is_quota_error(record.error_detail):
                # Not an agent outcome. Discard and stop — the dataset stays clean
                # and the next run picks up exactly here. The error text is kept
                # (not the episode) so the stop can be justified rather than assumed.
                result.stopped_on_quota = True
                result.quota_detail = record.error_detail
                result.quota_scope = quota_scope(record.error_detail)
                _note_attempt(result, item.episode_id, record,
                              f"quota ({result.quota_scope}), ended the sitting")
                break
            # A non-quota provider error is still not the agent's fault; skip it
            # rather than scoring it, but keep going — and say so.
            result.calls_made += record.api_calls
            result.discarded += 1
            result.discard_reasons.append(f"{item.episode_id}: {record.error_detail}")
            _note_attempt(result, item.episode_id, record, "provider error (non-quota)")
            continue

        if record.failure_mode == "timeout":
            # Scored as a failure per CLAUDE.md, but the cause is ambiguous — a
            # slow provider looks the same as a pathological agent. At a ~3x
            # budget margin it should never fire, so each one is worth a look
            # rather than a silent -1 on pass^k.
            result.timeouts += 1
            result.timeout_episodes.append(f"{record.episode_id}: {record.error_detail}")

        writer.append(record)
        result.completed += 1
        result.remaining -= 1
        result.succeeded += int(record.success)
        result.calls_made += record.api_calls
        result.cost_usd += record.cost_usd or 0.0
        if on_episode:
            on_episode(record)

        if record.cost_usd is not None and result.cost_before + result.cost_usd > budget:
            # Hard cost cap, flagged rather than a bare `break`: a silent stop is
            # indistinguishable from "campaign finished" in the output, and this one
            # can now actually fire. Unpriced models are bounded by quota instead.
            result.stopped_on_budget = True
            break

    return result


# The study's arms, in the order a quota-limited campaign should spend on them.
# Baseline first because every other arm is measured *against* it; the
# intervention arm next because it is the Stage-4 deliverable; the perturbation
# arms last because R_Rob is one dimension of three and the cheapest to defer.
# Ordering matters concretely: at 500 free-tier calls/day the first two arms
# complete in ~6 days and yield both headline results, while waiting on all four
# would surface nothing for ~12.
ARMS: list[tuple[str, dict]] = [
    ("baseline", {"perturbations": ("none",), "intervention": False}),
    ("intervention", {"perturbations": ("none",), "intervention": True}),
    # Declared post-hoc arm, run immediately after the pre-registered one because
    # together they are the Stage-4 deliverable and R_Rob is one dimension of three.
    ("intervention_loc", {"perturbations": ("none",), "intervention": True,
                          "intervention_variant": "localized"}),
    ("prompt", {"perturbations": ("prompt",), "intervention": False}),
    ("fault", {"perturbations": ("fault",), "intervention": False}),
    ("struct", {"perturbations": ("struct",), "intervention": False}),
    # The goal-only spec regime. Not a robustness perturbation and deliberately
    # NOT counted in R_Rob: the four wordings behind R_prompt are all recipes,
    # so R_prompt measures brittleness to rewording, while this measures whether
    # the agent can plan at all. Folding it into R_Rob would conflate the two and
    # retroactively move an already-reported number. It is the arm that can
    # produce the headline the enumerated baseline cannot — see PROGRESS.md.
    ("goal", {"perturbations": ("goal",), "intervention": False}),
]

ARM_NAMES = [name for name, _ in ARMS]

# `struct` is the Phase-7 stretch arm (R_struct is optional in
# R_Rob = mean(R_prompt, R_fault [, R_struct])). It is excluded by default
# because it is another ~1,400 calls — three more days against a 500/day
# ceiling — and would extend the study without being asked for. Opt in with
# `arh campaign --arms ...,struct`.
DEFAULT_ARMS: tuple[str, ...] = ("baseline", "intervention", "intervention_loc",
                                "prompt", "fault", "goal")


def arm_status(config: str, out_path: Path) -> list[dict]:
    """Pending/done counts per arm — what a resumable campaign has left to do."""
    rows = []
    for name, kw in ARMS:
        proj = projection(config, out_path, **kw)
        rows.append({"arm": name, "default": name in DEFAULT_ARMS, **proj})
    return rows


def run_all_arms(
    config: str,
    out_path: Path,
    *,
    arms: tuple[str, ...] | None = None,
    use_verifier_model: bool = False,
    on_episode: Callable[[EpisodeRecord], None] | None = None,
    on_arm: Callable[[str, CampaignResult], None] | None = None,
) -> dict:
    """Spend one sitting's quota across the arms, in ARMS order.

    A single-arm command wastes whatever quota is left when that arm completes —
    with a 500-call daily ceiling and a ~985-call arm, that is a real loss. This
    walks to the next arm instead, and stops the moment quota is gone.
    """
    wanted = DEFAULT_ARMS if arms is None else arms
    selected = [(n, kw) for n, kw in ARMS if n in wanted]
    totals = {"completed": 0, "succeeded": 0, "calls_made": 0, "discarded": 0,
              "timeouts": 0, "timeout_episodes": [], "remaining": 0,
              "stopped_on_quota": False, "stopped_on_budget": False, "arms": {},
              "quota_detail": None, "quota_scope": None, "key_rotations": 0,
              "attempts": {}}

    for name, kw in selected:
        pending = projection(config, out_path, **kw)["episodes_pending"]
        if pending == 0:
            totals["arms"][name] = {"skipped": True, "remaining": 0}
            continue

        result = run_campaign(config, out_path, on_episode=on_episode,
                              use_verifier_model=use_verifier_model, **kw)
        totals["completed"] += result.completed
        totals["succeeded"] += result.succeeded
        totals["calls_made"] += result.calls_made
        totals["discarded"] += result.discarded
        totals["timeouts"] += result.timeouts
        totals["timeout_episodes"] += result.timeout_episodes
        # Merged rather than replaced: the same work item can be attempted in more
        # than one arm, and a sitting's lost wall clock is the sum across arms.
        for episode_id, tally in result.attempts.items():
            into = totals["attempts"].setdefault(episode_id, AttemptTally())
            into.count += tally.count
            into.wall_s += tally.wall_s
            into.calls += tally.calls
            into.causes += tally.causes
        totals["key_rotations"] = max(totals["key_rotations"], result.key_rotations)
        totals["stopped_on_budget"] = totals["stopped_on_budget"] or result.stopped_on_budget
        totals["arms"][name] = {"skipped": False, "completed": result.completed,
                                "remaining": result.remaining,
                                "stopped_on_quota": result.stopped_on_quota}
        if on_arm:
            on_arm(name, result)
        if result.stopped_on_quota:
            totals["stopped_on_quota"] = True
            totals["quota_detail"] = result.quota_detail
            totals["quota_scope"] = result.quota_scope
            break       # the pool is gone; every later arm draws on the same one
        if result.stopped_on_budget:
            break       # the cap is campaign-wide, so later arms cannot proceed either

    totals["remaining"] = sum(
        projection(config, out_path, **kw)["episodes_pending"] for _, kw in selected
    )
    return totals


def campaign_cost_usd(out_path: Path) -> float:
    """Notional cost already recorded, across every arm in this campaign's sink."""
    if not out_path.exists():
        return 0.0
    return sum(r.cost_usd or 0.0 for r in read_records(out_path))


def observed_cost_per_bucket(out_path: Path) -> dict[int, float]:
    """Mean recorded cost per episode, per bucket — the basis for a projection.

    Measured, not assumed: cost per episode rises steeply with horizon (a b40
    episode costs ~10x a b05 one), so a single per-episode average would badly
    misprice a campaign whose remaining work is bucket-skewed.
    """
    if not out_path.exists():
        return {}
    by_bucket: dict[int, list[float]] = defaultdict(list)
    for r in read_records(out_path):
        if r.cost_usd is not None:
            by_bucket[r.bucket].append(r.cost_usd)
    return {b: sum(v) / len(v) for b, v in by_bucket.items() if v}


def projection(config: str, out_path: Path,
               perturbations: tuple[str, ...] = ("none",),
               intervention: bool = False,
               intervention_variant: str = "pruned") -> dict:
    """What a campaign would cost before it is authorised to spend anything.

    Takes the same kwargs as an `ARMS` entry, because `run_all_arms` splats an
    arm's dict into both this and `run_campaign` — a parameter missing here is a
    TypeError at the moment a sitting starts, not at import.
    """
    items = plan_campaign(config, perturbations=perturbations, intervention=intervention,
                          intervention_variant=intervention_variant)
    done = EpisodeWriter(out_path).completed_ids()
    pending = [w for w in items if w.episode_id not in done]
    canonical = sum(w.est_calls for w in pending)

    # Cost projection from measured per-bucket means. None when nothing has been
    # recorded yet — a projection with no basis is a guess, and CLAUDE.md forbids
    # inventing one. Buckets with no history fall back to the overall mean.
    per_bucket = observed_cost_per_bucket(out_path)
    est_cost = None
    if per_bucket:
        fallback = sum(per_bucket.values()) / len(per_bucket)
        est_cost = sum(per_bucket.get(w.task.bucket, fallback) for w in pending)

    return {
        "episodes_total": len(items),
        "episodes_done": len(items) - len(pending),
        "episodes_pending": len(pending),
        "est_model_calls": canonical,                       # lower bound
        "est_model_calls_observed": int(canonical * OBSERVED_CALL_MULTIPLIER),
        "est_cost_usd": est_cost,                           # notional, standard tier
        "cost_so_far_usd": campaign_cost_usd(out_path),
        "buckets": sorted({w.task.bucket for w in items}),
    }
