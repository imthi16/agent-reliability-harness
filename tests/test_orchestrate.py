"""Campaign orchestration: planning, resumability, and quota handling.

The load-bearing test here is that a quota failure never reaches the dataset.
A harness failure recorded as `success=False` would depress pass^k and the
horizon fit with failures the agent never caused — an error that is invisible
in the output and fatal to the finding.
"""

import pytest

from arh.config import PLANS, get_settings
from arh.runner.orchestrate import (
    is_quota_error,
    quota_scope,
    plan_campaign,
    projection,
    run_campaign,
)
from arh.runner.record import EpisodeWriter, read_records


# ------------------------------------------------------------------ planning


def test_smoke_plan_matches_the_config():
    plan, items = PLANS["smoke"], plan_campaign("smoke")
    assert len(items) == 12 * plan.k_runs * len(plan.temperatures) == 48
    assert len({w.episode_id for w in items}) == len(items), "episode_ids must be unique"
    assert {w.task.bucket for w in items} == {5, 10, 20, 40}


def test_full_plan_covers_both_temperatures():
    items = plan_campaign("full")
    assert len(items) == 36 * 8 * 2 == 576
    assert {w.temperature for w in items} == {0.0, 0.7}


def test_prompt_perturbation_cycles_committed_paraphrases():
    items = plan_campaign("smoke", perturbations=("prompt",))
    assert {w.wording_index for w in items} == {1, 2, 3}
    assert all(w.wording_index == 0 for w in plan_campaign("smoke"))


def test_projection_is_a_lower_bound_not_a_guess(tmp_path):
    proj = projection("smoke", tmp_path / "none.jsonl")
    assert proj["episodes_pending"] == 48
    # canonical path only: bucket actions + final answer + confidence turn
    assert proj["est_model_calls"] == sum(w.task.bucket + 2 for w in plan_campaign("smoke"))


# ------------------------------------------------------------------ quota classification


@pytest.mark.parametrize("detail", [
    "ChatGoogleGenerativeAIError: 429 RESOURCE_EXHAUSTED. quota exceeded",
    "RateLimitError: rate limit reached",
    "429 Too Many Requests",
])
def test_quota_errors_are_recognised(detail):
    assert is_quota_error(detail) is True


@pytest.mark.parametrize("detail", [
    None, "", "ValueError: no such table 'g1a'", "TimeoutError: node timed out",
])
def test_non_quota_failures_are_not_mistaken_for_quota(detail):
    assert is_quota_error(detail) is False


# The two pools have opposite remedies (wait 24h vs lower REQUESTS_PER_SECOND) and
# identical error classes, so the campaign must not report one as the other.


def test_daily_quota_id_is_classified_per_day():
    # Verbatim shape of the live 429 for gemini-3.1-flash-lite, 2026-07-29.
    detail = ("ChatGoogleGenerativeAIError: 429 RESOURCE_EXHAUSTED. violations: "
              "[{quotaMetric: 'generativelanguage.googleapis.com/generate_requests', "
              "quotaId: 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
              "quotaValue: '500'}] retryDelay: '6s'")
    assert quota_scope(detail) == "per_day"


def test_per_day_wins_over_a_substring_that_also_looks_per_minute():
    """`...PerDayPerProjectPerModel...` must not be read as a per-minute quota.

    Ordering, not cleverness: a naive scan for 'perminute' over a string containing
    'PerDayPerProjectPerModel' is safe today only because that id has no 'PerMinute'
    in it. Pinning the precedence keeps a future marker addition from flipping the
    classification of the one quota the whole schedule is built around.
    """
    detail = "429 quotaId: 'GenerateRequestsPerDayPerProjectPerModel-FreeTier' PerMinute"
    assert quota_scope(detail) == "per_day"


def test_per_minute_quota_is_classified_per_minute():
    detail = ("ChatGoogleGenerativeAIError: 429 RESOURCE_EXHAUSTED. quotaId: "
              "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', quotaValue: '20'")
    assert quota_scope(detail) == "per_minute"


def test_a_429_naming_no_interval_is_reported_as_unspecified_not_guessed():
    """The observed per-minute error names no interval at all.

    'unspecified' is the honest answer and the campaign prints the raw text instead;
    silently defaulting to 'per_day' would assert a 24h wait the provider never said.
    """
    detail = ("ChatGoogleGenerativeAIError: 429 RESOURCE_EXHAUSTED. "
              "generate_content_free_tier_requests, limit: 20")
    assert quota_scope(detail) == "unspecified"


def test_quota_stop_keeps_the_429_that_justified_it(tmp_path, patched):
    """A stop must carry its evidence, not just its conclusion.

    Before this, the error text was discarded with the episode, so every
    'stopped on daily quota' line in the cron log was an assumption. A per-minute
    pacing fault would have produced exactly that line, four hours apart, forever,
    while the day's pool went unspent — the same shape of silent no-progress
    failure PROGRESS.md records for the timezone bug.
    """
    out = tmp_path / "episodes.jsonl"
    detail = ("429 RESOURCE_EXHAUSTED quotaId: "
              "'GenerateRequestsPerDayPerProjectPerModel-FreeTier' quotaValue: '500'")
    patched(_StubEpisode(fail_at=3, error_detail=detail))

    result = run_campaign("smoke", out)

    assert result.stopped_on_quota is True
    assert result.quota_detail == detail, "the 429 must survive the discarded episode"
    assert result.quota_scope == "per_day"


def test_per_minute_stop_is_distinguishable_from_the_daily_stop(tmp_path, patched):
    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode(
        fail_at=2,
        error_detail="429 RESOURCE_EXHAUSTED quotaId: 'GenerateRequestsPerMinute-FreeTier'"))

    result = run_campaign("smoke", out)

    assert result.stopped_on_quota is True
    assert result.quota_scope == "per_minute", (
        "reported as the daily pool, this sends the operator away for 24h from a "
        "fault that a REQUESTS_PER_SECOND change fixes immediately"
    )


# ------------------------------------------------------------------ key rotation


_PER_DAY = ("429 RESOURCE_EXHAUSTED quotaId: "
            "'GenerateRequestsPerDayPerProjectPerModel-FreeTier' quotaValue: '500'")
_PER_MINUTE = "429 RESOURCE_EXHAUSTED quotaId: 'GenerateRequestsPerMinute-FreeTier'"


class _StubDrainedPool:
    """Fails with a quota error while the rotator sits on an 'exhausted' key.

    Models the real situation: key 1's per-day pool is gone, key 2's is fresh.
    """

    def __init__(self, detail, drained_indices=(0,), wall_s=0.0):
        self.detail, self.drained = detail, set(drained_indices)
        self.wall_s = wall_s
        self.calls = 0
        self.attempted_ids: list[str] = []

    def __call__(self, task, model, **kw):
        from arh.agent.keys import get_rotator
        from arh.runner.record import EpisodeRecord
        self.calls += 1
        eid = (f"{task.task_id}|k{kw['k_index']}|t{kw['temperature']}"
               f"|{kw['perturbation']}|base")
        self.attempted_ids.append(eid)
        drained = get_rotator("google")._i in self.drained
        return EpisodeRecord(
            episode_id=eid, task_id=task.task_id, domain=task.domain,
            bucket=task.bucket, variant=task.variant, seed=task.seed,
            k_index=kw["k_index"], temperature=kw["temperature"],
            perturbation=kw["perturbation"], success=not drained, api_calls=3,
            failure_mode="provider_error" if drained else None,
            error_detail=self.detail if drained else None,
            wall_time_s=self.wall_s,
        )


@pytest.fixture
def two_keys(monkeypatch):
    from arh.agent import keys as keys_mod
    keys_mod.reset_rotator()
    monkeypatch.setenv("GOOGLE_API_KEY", "k1")
    monkeypatch.setenv("GOOGLE_API_KEY_2", "k2")
    for n in range(3, 9):
        monkeypatch.delenv(f"GOOGLE_API_KEY_{n}", raising=False)
    yield
    keys_mod.reset_rotator()


def test_per_day_quota_rotates_and_retries_the_same_episode(tmp_path, patched, two_keys):
    """The rotated-past episode must be re-run, not skipped.

    The quota-failed episode is discarded and never written, so `continue`-ing to
    the next item would leave a hole in the dataset that only the next sitting
    would discover — and pass^k would be computed over a task with fewer runs
    than its siblings without anything saying so.
    """
    out = tmp_path / "episodes.jsonl"
    stub = patched(_StubDrainedPool(_PER_DAY))

    result = run_campaign("smoke", out, max_episodes=3)

    assert result.key_rotations == 1
    assert result.stopped_on_quota is False, "a fresh pool was available"
    assert result.completed == 3
    # The first item was attempted twice: once on the drained key, once after.
    assert stub.attempted_ids[0] == stub.attempted_ids[1]
    written = [r.episode_id for r in read_records(out)]
    assert len(written) == len(set(written)) == 3, "no duplicate, no hole"


def test_a_per_minute_429_does_not_burn_the_key_list(tmp_path, patched, two_keys):
    """Pacing is a property of this process, not of the credential.

    Every key shares the rate limiter, so rotating on a per-minute 429 would spend
    the whole key list against a fault none of them can escape — and would then
    report a genuine per-day stop with no keys left to try.
    """
    out = tmp_path / "episodes.jsonl"
    patched(_StubDrainedPool(_PER_MINUTE))

    result = run_campaign("smoke", out)

    assert result.key_rotations == 0
    assert result.stopped_on_quota is True
    assert result.quota_scope == "per_minute"


def test_rotation_stops_cleanly_once_every_pool_is_drained(tmp_path, patched, two_keys):
    out = tmp_path / "episodes.jsonl"
    patched(_StubDrainedPool(_PER_DAY, drained_indices=(0, 1)))

    result = run_campaign("smoke", out)

    assert result.key_rotations == 1, "tried the second key exactly once"
    assert result.stopped_on_quota is True
    assert result.quota_scope == "per_day"
    assert result.completed == 0
    assert read_records(out) == [] if out.exists() else True


# ------------------------------------------------------------------ execution


class _StubEpisode:
    """Stands in for run_episode so the campaign is testable without a provider."""

    def __init__(self, *, fail_at=None, error_detail=None):
        self.fail_at, self.error_detail = fail_at, error_detail
        self.calls = 0

    def __call__(self, task, model, **kw):
        from arh.runner.record import EpisodeRecord
        self.calls += 1
        quota = self.fail_at is not None and self.calls > self.fail_at
        return EpisodeRecord(
            episode_id=f"{task.task_id}|k{kw['k_index']}|t{kw['temperature']}"
                       f"|{kw['perturbation']}|base",
            task_id=task.task_id, domain=task.domain, bucket=task.bucket,
            variant=task.variant, seed=task.seed, k_index=kw["k_index"],
            temperature=kw["temperature"], perturbation=kw["perturbation"],
            success=not quota, api_calls=3,
            failure_mode="provider_error" if quota else None,
            error_detail=self.error_detail if quota else None,
        )


@pytest.fixture
def patched(monkeypatch):
    def _apply(stub):
        monkeypatch.setattr("arh.runner.orchestrate.run_episode", stub)
        monkeypatch.setattr("arh.runner.orchestrate.make_model", lambda *a, **k: object())
        return stub
    return _apply


def test_quota_failure_is_never_written_to_the_dataset(tmp_path, patched):
    """The invariant: harness failures must not become agent outcomes."""
    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode(fail_at=5, error_detail="429 RESOURCE_EXHAUSTED quota exceeded"))

    result = run_campaign("smoke", out)

    assert result.stopped_on_quota is True
    assert result.completed == 5
    records = read_records(out)
    assert len(records) == 5
    assert all(r.failure_mode != "provider_error" for r in records)
    assert all(r.success for r in records), "no failed episode should have been invented"


def test_campaign_resumes_without_respending(tmp_path, patched):
    out = tmp_path / "episodes.jsonl"
    stub = patched(_StubEpisode(fail_at=5, error_detail="429 quota"))
    first = run_campaign("smoke", out)
    assert first.completed == 5

    stub2 = patched(_StubEpisode())          # quota restored
    second = run_campaign("smoke", out, max_episodes=10)

    assert second.skipped == 5, "already-recorded episodes must not be re-run"
    assert second.completed == 10
    assert stub2.calls == 10
    assert len({r.episode_id for r in read_records(out)}) == 15


def test_completed_campaign_is_a_no_op(tmp_path, patched):
    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode())
    run_campaign("smoke", out)
    again = run_campaign("smoke", out)
    assert again.completed == 0 and again.skipped == 48 and again.done


def test_max_episodes_bounds_a_single_sitting(tmp_path, patched):
    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode())
    result = run_campaign("smoke", out, max_episodes=7)
    assert result.completed == 7
    assert result.remaining == 41
    assert not result.done


def test_non_quota_provider_error_is_skipped_not_scored(tmp_path, patched):
    """A transport blip is not evidence about the agent either."""
    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode(fail_at=3, error_detail="SSLError: handshake failed"))
    result = run_campaign("smoke", out, max_episodes=6)

    assert result.stopped_on_quota is False
    assert result.completed == 3, "only the clean episodes are recorded"
    assert len(read_records(out)) == 3


class _ArmAwareStub:
    """Like _StubEpisode, but builds ids with the real `episode_id`.

    Necessary for multi-arm tests: a stub that hardcodes the `|base` suffix gives
    the intervention arm the *same* ids as the control arm, so the resume logic
    would treat the treated arm as already complete and silently run nothing.
    """

    def __init__(self, *, quota_after=None):
        self.quota_after = quota_after
        self.calls = 0
        # Variant included: both intervention arms are ("none", True), so a stub
        # blind to the variant cannot tell the pre-registered arm from the post-hoc
        # one and every ordering assertion below would silently collapse them.
        self.seen: list[tuple[str, bool, str]] = []

    def __call__(self, task, model, **kw):
        from arh.runner.episode import episode_id
        from arh.runner.record import EpisodeRecord
        self.calls += 1
        quota = self.quota_after is not None and self.calls > self.quota_after
        self.seen.append((kw["perturbation"], kw["intervention"],
                          kw.get("intervention_variant", "pruned")))
        return EpisodeRecord(
            episode_id=episode_id(task, kw["k_index"], kw["temperature"],
                                  kw["perturbation"], kw["intervention"],
                                  kw.get("intervention_variant", "pruned")),
            task_id=task.task_id, domain=task.domain, bucket=task.bucket,
            variant=task.variant, seed=task.seed, k_index=kw["k_index"],
            temperature=kw["temperature"], perturbation=kw["perturbation"],
            intervention=kw["intervention"], success=not quota, api_calls=3,
            intervention_variant=kw.get("intervention_variant", "pruned"),
            failure_mode="provider_error" if quota else None,
            error_detail="RESOURCE_EXHAUSTED: quota" if quota else None,
        )


def test_arms_run_in_priority_order(tmp_path, patched):
    """Baseline before intervention before the perturbation arms.

    The order is what makes a quota-limited study useful early: both headline
    results land once the first two arms finish, instead of nothing landing until
    all four do.
    """
    from arh.runner.orchestrate import ARM_NAMES, DEFAULT_ARMS, run_all_arms

    stub = patched(_ArmAwareStub())
    run_all_arms("smoke", tmp_path / "e.jsonl")

    # intervention_loc is the declared post-hoc arm; it runs straight after the
    # pre-registered one because together they are the Stage-4 deliverable, and
    # before the perturbation arms because R_Rob is one dimension of three.
    # `goal` runs last of the defaults: it is the newest arm and the other five
    # are already complete, so a sitting spends its whole quota there.
    assert DEFAULT_ARMS == ("baseline", "intervention", "intervention_loc",
                            "prompt", "fault", "goal")
    # struct is defined but not default: it is the Phase-7 stretch arm and would
    # add ~3 days to a quota-bound schedule nobody asked to extend.
    assert ARM_NAMES == ["baseline", "intervention", "intervention_loc",
                         "prompt", "fault", "struct", "goal"]
    order, seen = [], set()
    for pert, iv, var in stub.seen:
        key = (f"intervention:{var}" if iv else pert)
        if key not in seen:
            seen.add(key)
            order.append(key)
    assert order == ["none", "intervention:pruned", "intervention:localized",
                     "prompt", "fault", "goal"]


def test_all_arms_complete_and_are_not_double_counted(tmp_path, patched):
    from arh.runner.orchestrate import DEFAULT_ARMS, run_all_arms

    out = tmp_path / "e.jsonl"
    patched(_ArmAwareStub())
    totals = run_all_arms("smoke", out)

    expected = len(DEFAULT_ARMS) * 48
    assert totals["completed"] == expected
    assert totals["remaining"] == 0
    records = read_records(out)
    assert len(records) == expected
    # The real risk when an arm is added: two arms colliding on episode_id, which
    # makes the second look already-complete and silently run nothing.
    assert len({r.episode_id for r in records}) == expected, "ids must be unique per arm"

    # A second sitting must spend nothing.
    again = run_all_arms("smoke", out)
    assert again["completed"] == 0 and again["remaining"] == 0


def test_quota_stop_halts_every_later_arm(tmp_path, patched):
    """The daily pool is shared, so continuing to the next arm would only 429."""
    from arh.runner.orchestrate import run_all_arms

    out = tmp_path / "e.jsonl"
    stub = patched(_ArmAwareStub(quota_after=10))
    totals = run_all_arms("smoke", out)

    assert totals["stopped_on_quota"] is True
    assert totals["completed"] == 10
    from arh.runner.orchestrate import DEFAULT_ARMS
    assert totals["remaining"] == len(DEFAULT_ARMS) * 48 - 10
    assert all(not iv for _, iv, _ in stub.seen), "must not have reached the intervention arm"
    assert len(read_records(out)) == 10


def test_arm_subset_is_honoured(tmp_path, patched):
    from arh.runner.orchestrate import run_all_arms

    out = tmp_path / "e.jsonl"
    stub = patched(_ArmAwareStub())
    totals = run_all_arms("smoke", out, arms=("baseline", "fault"))

    assert totals["completed"] == 2 * 48
    assert {pert for pert, _, _ in stub.seen} == {"none", "fault"}
    assert set(totals["arms"]) == {"baseline", "fault"}, "unselected arms must not run"


def test_arm_status_reports_pending_per_arm(tmp_path, patched):
    from arh.runner.orchestrate import arm_status, run_campaign

    out = tmp_path / "e.jsonl"
    patched(_ArmAwareStub())
    run_campaign("smoke", out, max_episodes=5)          # partial baseline only

    rows = {r["arm"]: r for r in arm_status("smoke", out)}
    assert rows["baseline"]["episodes_done"] == 5
    assert rows["baseline"]["episodes_pending"] == 43
    assert rows["intervention"]["episodes_done"] == 0
    assert rows["fault"]["episodes_pending"] == 48


def test_discarded_episodes_are_counted_and_named(tmp_path, patched):
    """A silent discard is how a systematic harness defect hides.

    If a bug only crashed long or floundering episodes, dropping them without a
    word would remove exactly the failures from the dataset and improve every
    metric — so the count and the reasons are part of the result.
    """
    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode(fail_at=2, error_detail="SSLError: handshake failed"))
    result = run_campaign("smoke", out, max_episodes=5)

    assert result.discarded == 3
    assert len(result.discard_reasons) == 3
    assert all("SSLError" in r for r in result.discard_reasons)
    assert result.completed == 2


# ------------------------------------------------------------------ concurrency


def test_lock_prevents_two_campaigns_racing_one_file(tmp_path):
    """Two concurrent campaigns each snapshot completed_ids and redo each other's work."""
    from arh.runner.orchestrate import CampaignLocked, campaign_lock

    out = tmp_path / "episodes.jsonl"
    with campaign_lock(out):
        with pytest.raises(CampaignLocked):
            with campaign_lock(out):
                pass
    with campaign_lock(out):        # released after the first block exits
        pass


def test_duplicate_episode_ids_are_collapsed_on_read(tmp_path, patched):
    """A duplicate would be double-counted by pass^k and every consistency metric."""
    from arh.runner.record import read_records

    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode())
    run_campaign("smoke", out, max_episodes=3)
    raw_lines = out.read_text().strip().split("\n")
    out.write_text("\n".join(raw_lines + raw_lines) + "\n")   # simulate the race

    assert len(read_records(out, dedupe=False)) == 6
    assert len(read_records(out)) == 3


def test_struct_arm_is_defined_but_not_run_by_default(tmp_path, patched):
    """R_struct is optional in R_Rob, and the arm costs ~3 more days of quota.

    It must be reachable (`--arms ...,struct`) but never extend the schedule on
    its own.
    """
    from arh.runner.orchestrate import run_all_arms

    out = tmp_path / "e.jsonl"
    stub = patched(_ArmAwareStub())
    run_all_arms("smoke", out)
    assert "struct" not in {pert for pert, _, _ in stub.seen}

    stub2 = patched(_ArmAwareStub())
    run_all_arms("smoke", out, arms=("struct",))
    assert {pert for pert, _, _ in stub2.seen} == {"struct"}
    from arh.runner.orchestrate import DEFAULT_ARMS
    assert len(read_records(out)) == (len(DEFAULT_ARMS) + 1) * 48


def test_timeouts_are_scored_but_counted_separately(tmp_path, patched):
    """A timeout is recorded as an agent failure (CLAUDE.md) yet its cause is
    ambiguous — a slow provider looks exactly like a floundering agent. It must
    land in the dataset AND be surfaced, not vanish into pass^k as a silent -1.
    """
    from arh.runner.episode import episode_id
    from arh.runner.record import EpisodeRecord

    class _TimingOut:
        def __init__(self):
            self.calls = 0

        def __call__(self, task, model, **kw):
            self.calls += 1
            timed_out = self.calls <= 2
            return EpisodeRecord(
                episode_id=episode_id(task, kw["k_index"], kw["temperature"],
                                      kw["perturbation"], kw["intervention"]),
                task_id=task.task_id, domain=task.domain, bucket=task.bucket,
                variant=task.variant, seed=task.seed, k_index=kw["k_index"],
                temperature=kw["temperature"], perturbation=kw["perturbation"],
                success=not timed_out, api_calls=3,
                failure_mode="timeout" if timed_out else None,
                error_detail="episode wall clock exceeded 320s" if timed_out else None,
            )

    out = tmp_path / "e.jsonl"
    patched(_TimingOut())
    result = run_campaign("smoke", out, max_episodes=4)

    assert result.timeouts == 2
    assert result.discarded == 0, "a timeout is scored, unlike a harness failure"
    assert result.completed == 4, "timed-out episodes still enter the dataset"
    assert len(read_records(out)) == 4
    assert sum(1 for r in read_records(out) if r.failure_mode == "timeout") == 2
    assert all("wall clock" in line for line in result.timeout_episodes)


# ------------------------------------------------------------------ cost cap


class _PricedStub:
    """Records a fixed notional cost per episode."""

    def __init__(self, cost=1.0):
        self.cost = cost
        self.calls = 0

    def __call__(self, task, model, **kw):
        from arh.runner.episode import episode_id
        from arh.runner.record import EpisodeRecord
        self.calls += 1
        return EpisodeRecord(
            episode_id=episode_id(task, kw["k_index"], kw["temperature"],
                                  kw["perturbation"], kw["intervention"]),
            task_id=task.task_id, domain=task.domain, bucket=task.bucket,
            variant=task.variant, seed=task.seed, k_index=kw["k_index"],
            temperature=kw["temperature"], perturbation=kw["perturbation"],
            intervention=kw["intervention"], success=True, api_calls=3,
            cost_usd=self.cost,
        )


def test_budget_stop_is_flagged_not_silent(tmp_path, patched, monkeypatch):
    """A bare `break` on the cost cap is indistinguishable from 'campaign finished'.

    It also could not fire before Gemini prices were verified, so the path was
    never exercised: cost_usd was None for every episode.
    """
    monkeypatch.setenv("ARH_BUDGET_USD", "3.0")
    get_settings.cache_clear()

    out = tmp_path / "e.jsonl"
    patched(_PricedStub(cost=1.0))
    result = run_campaign("smoke", out)

    assert result.stopped_on_budget is True
    assert result.stopped_on_quota is False
    assert result.completed == 4, "stops once cumulative cost exceeds the cap"
    assert result.remaining == 44
    get_settings.cache_clear()


def test_budget_cap_counts_the_whole_campaign_not_one_sitting(tmp_path, patched, monkeypatch):
    """CLAUDE.md calls ARH_BUDGET_USD a 'hard cost cap per campaign'.

    Counting only the current sitting made it unable to do that job: a resumable
    study of many cheap sittings would sail past the cap, which is exactly the
    shape of this campaign (~12 sittings at well under $1 each against a $5 cap).
    """
    monkeypatch.setenv("ARH_BUDGET_USD", "3.0")
    get_settings.cache_clear()

    out = tmp_path / "e.jsonl"
    patched(_PricedStub(cost=1.0))

    first = run_campaign("smoke", out, max_episodes=2)
    assert first.stopped_on_budget is False, "2 x $1 is under the $3 cap"
    assert first.cost_before == pytest.approx(0.0)

    second = run_campaign("smoke", out, max_episodes=5)
    assert second.cost_before == pytest.approx(2.0), "must see the earlier sitting's spend"
    assert second.stopped_on_budget is True
    assert len(read_records(out)) < 7, "the cap bit partway through the second sitting"
    get_settings.cache_clear()


def test_projection_reports_cost_from_measured_episodes(tmp_path, patched):
    out = tmp_path / "e.jsonl"
    patched(_PricedStub(cost=0.5))
    run_campaign("smoke", out, max_episodes=4)

    proj = projection("smoke", out)
    assert proj["cost_so_far_usd"] == pytest.approx(2.0)
    assert proj["est_cost_usd"] == pytest.approx(0.5 * proj["episodes_pending"])


def test_projection_has_no_cost_basis_before_any_episode(tmp_path):
    """A projection with nothing to extrapolate from is null, not a guess."""
    proj = projection("smoke", tmp_path / "none.jsonl")
    assert proj["est_cost_usd"] is None
    assert proj["cost_so_far_usd"] == 0.0


# --------------------------------------------- the ledger of invisible attempts


@pytest.fixture
def three_keys(monkeypatch):
    from arh.agent import keys as keys_mod
    keys_mod.reset_rotator()
    for n, val in enumerate(("k1", "k2", "k3")):
        monkeypatch.setenv("GOOGLE_API_KEY" if n == 0 else f"GOOGLE_API_KEY_{n + 1}", val)
    for n in range(4, 9):
        monkeypatch.delenv(f"GOOGLE_API_KEY_{n}", raising=False)
    yield
    keys_mod.reset_rotator()


def test_a_rotated_past_attempt_is_counted_with_its_wall_clock(tmp_path, patched, two_keys):
    """A quota-failed attempt spends wall clock and calls, then is never written.

    Without this ledger the spend is invisible: the retry succeeds, the episode
    that lands looks ordinary, and the minutes burned on the drained pool appear
    nowhere. That is what made a 2h13m stall undiagnosable on 2026-07-30.
    """
    out = tmp_path / "episodes.jsonl"
    stub = patched(_StubDrainedPool(_PER_DAY, wall_s=90.0))

    result = run_campaign("smoke", out, max_episodes=3)

    assert result.completed == 3, "the retried episodes still landed"
    # Exactly one attempt was discarded, on the item that met the drained pool.
    assert result.attempts_discarded == 1
    assert list(result.attempts) == [stub.attempted_ids[0]]
    tally = result.attempts[stub.attempted_ids[0]]
    assert tally.count == 1
    assert tally.wall_s == pytest.approx(90.0)
    assert tally.calls == 3, "quota-failed calls were still spent against the pool"
    assert "rotated to key 2 of 2" in tally.causes[0]


def test_repeated_attempts_on_one_item_are_attributable_to_it(tmp_path, patched, three_keys):
    """The shape of the 2026-07-30 stall: one work item eats the whole window.

    Three drained pools means three attempts on the *same* item — rotate, retry,
    rotate, retry, stop — each paying a full episode deadline and none written.
    The sitting then shows a long gap with no episodes, and the ledger is the only
    thing that can name where the time went.
    """
    out = tmp_path / "episodes.jsonl"
    stub = patched(_StubDrainedPool(_PER_DAY, drained_indices=(0, 1, 2), wall_s=1800.0))

    result = run_campaign("smoke", out)

    assert result.completed == 0 and result.stopped_on_quota is True
    assert result.key_rotations == 2
    stalled = stub.attempted_ids[0]
    assert list(result.attempts) == [stalled], "one item, named"
    assert result.attempts[stalled].count == 3, "two rotations plus the final stop"
    assert result.attempts_wall_s == pytest.approx(5400.0)
    # The attempt whose 429 ends the sitting is in the ledger too, so the
    # sitting's wall clock adds up instead of losing its last episode-deadline.
    assert "ended the sitting" in result.attempts[stalled].causes[-1]


def test_a_clean_sitting_has_an_empty_ledger(tmp_path, patched):
    """No discards means nothing to explain — the ledger must not invent entries."""
    out = tmp_path / "episodes.jsonl"
    patched(_StubEpisode())

    result = run_campaign("smoke", out, max_episodes=4)

    assert result.attempts == {}
    assert result.attempts_discarded == 0 and result.attempts_wall_s == 0.0


def test_the_ledger_names_the_item_and_its_wall_clock_in_the_summary(capsys):
    """A ledger nobody prints answers nothing. Pin the line the operator reads."""
    from arh.cli import _print_attempts
    from arh.runner.orchestrate import AttemptTally

    _print_attempts({
        "files-b40-t1|k2|t0.7|none|base": AttemptTally(
            count=4, wall_s=8000.0, calls=187, causes=["quota (per_day), rotated to key 2 of 3"]),
    })

    out = capsys.readouterr().out
    assert "files-b40-t1|k2|t0.7|none|base" in out
    assert "2h13m" in out, "wall clock is the number that makes a stall legible"
    assert "187 calls" in out
