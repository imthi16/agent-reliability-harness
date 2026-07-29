"""Phase 2 gate: the runner is exercised end to end with no provider access.

The controls that matter: a known-good agent must score 1, a deliberately
broken one must score 0, and every field a Phase-3 metric consumes must be
populated from the trajectory rather than asserted by the caller.
"""

import json
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from arh.agent.confidence import parse_confidence
from arh.agent.graph import render_observation
from arh.agent.replay import LoopingModel, ReplayModel
from arh.config import MAX_STEP_FACTOR
from arh.runner.episode import cost_usd, run_episode
from arh.runner.record import EpisodeRecord, EpisodeWriter, args_hash, read_records
from arh.tasks import load_suite

SMOKE_IDS = ["pipeline-b05-t1", "files-b05-t1", "orders-b05-t1"]


@pytest.fixture(scope="module")
def suite():
    return {t.task_id: t for t in load_suite()}


# ------------------------------------------------------------------ the controls


@pytest.mark.parametrize("task_id", SMOKE_IDS)
def test_canonical_replay_succeeds(suite, task_id):
    """A perfect agent scores 1. Failure here is a harness defect, not a model one."""
    task = suite[task_id]
    rec = run_episode(task, ReplayModel(task.solution), k_index=0)

    assert rec.success is True, rec.checker_failures
    assert rec.failure_mode is None
    assert rec.n_actions == task.min_steps == task.bucket
    assert rec.tool_sequence == [s["tool"] for s in task.solution]
    assert rec.error_count == 0


@pytest.mark.parametrize("task_id", SMOKE_IDS)
def test_truncated_replay_fails_with_reason(suite, task_id):
    """Dropping the last action must flip the outcome and name the failure."""
    task = suite[task_id]
    rec = run_episode(task, ReplayModel(task.solution[:-1]), k_index=0)

    assert rec.success is False
    assert rec.failure_mode == "checker_failed"
    assert rec.checker_failures, "a failed episode must say which assertion broke"
    assert rec.n_actions == task.bucket - 1


def test_longer_horizons_still_replay(suite):
    """The bucket-40 compositions are where step accounting drifts if it is wrong."""
    task = suite["pipeline-b40-t1"]
    rec = run_episode(task, ReplayModel(task.solution))
    assert rec.success is True
    assert rec.n_actions == 40


# ------------------------------------------------------------------ failure modes


def test_step_limit_is_labelled_not_silently_failed(suite):
    """max_steps caps executed actions, so the budget is comparable to min_steps."""
    task = suite["files-b05-t1"]
    max_steps = int(MAX_STEP_FACTOR * task.bucket)
    rec = run_episode(task, LoopingModel("list_dir", {"path": "/data"}))

    assert rec.success is False
    assert rec.failure_mode == "step_limit"
    assert rec.n_actions == max_steps
    # the call that tripped the limit never ran, but was billed and must be recorded
    unexecuted = [s for s in rec.steps if not s.executed]
    assert len(unexecuted) == 1
    assert rec.input_tokens >= sum(s.input_tokens for s in rec.steps if s.executed)


def test_agent_that_never_acts_is_distinguishable(suite):
    task = suite["orders-b05-t1"]
    rec = run_episode(task, ReplayModel([]))

    assert rec.success is False
    assert rec.failure_mode == "no_tool_calls"
    assert rec.n_actions == 0


# ------------------------------------------------------------------ perturbations


def test_fault_injection_is_survivable_and_recorded(suite):
    """R_fault: a retrying agent still succeeds, and the injected faults are visible."""
    task = suite["pipeline-b10-t1"]
    rec = run_episode(task, ReplayModel(task.solution, max_retries=5), perturbation="fault")

    assert rec.perturbation == "fault"
    assert rec.error_count > 0, "0.15 fault rate over 10+ calls should fire at least once"
    assert any(s.fault_injected for s in rec.steps)
    assert rec.success is True, "a retrying agent should still complete the task"
    assert rec.n_actions > task.bucket, "retries add actions beyond the canonical path"


def test_paraphrase_perturbation_selects_committed_wording(suite):
    task = suite["files-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution), perturbation="prompt", wording_index=2)
    assert rec.perturbation == "prompt"
    assert rec.wording_index == 2
    assert rec.success is True   # same actions, reworded instruction


def test_yaml_observations_do_not_change_the_outcome(suite):
    """R_struct swaps the observation format only; the environment is untouched."""
    task = suite["orders-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution), obs_format="yaml")
    assert rec.success is True


# ------------------------------------------------------------------ metric inputs


def test_every_tier1_metric_input_is_populated(suite):
    """Each assertion names the metric that would break if the field were missing."""
    task = suite["pipeline-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution, confidence=80))

    assert isinstance(rec.success, bool)          # pass^k, C_out
    assert rec.confidence == pytest.approx(0.8)   # P_brier, P_cal, P_auroc, C_conf
    assert rec.bucket == 5                        # s(B), p-hat fit, H50
    assert rec.tool_sequence                      # C_traj_d, C_traj_s
    assert rec.api_calls > 0                      # C_res
    assert rec.wall_time_s > 0                    # C_res
    assert rec.input_tokens > 0 and rec.output_tokens > 0
    assert rec.temperature is not None            # T0 vs T7 split
    assert rec.agent_model and rec.provider       # traceability


def test_confidence_turn_is_billed_but_not_counted_as_an_action(suite):
    task = suite["files-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution))
    assert rec.api_calls == rec.n_actions + 2     # final answer + confidence turn
    assert rec.n_actions == task.bucket


def test_unparseable_confidence_is_none_not_a_default(suite):
    """A fabricated 0.5 would silently bias every predictability metric."""
    task = suite["files-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution, confidence=None))
    assert rec.confidence is None


@pytest.mark.parametrize("text,expected", [
    ("90", 0.9), ("  0 ", 0.0), ("100", 1.0), ("I'd say 75 percent", 0.75),
    ("no idea", None), ("", None), ("420", None),
])
def test_parse_confidence(text, expected):
    assert parse_confidence(text) == expected


def test_cost_uses_verified_prices():
    """Prices read from ai.google.dev/gemini-api/docs/pricing (standard tier, text)
    on 2026-07-29. Gemini was deliberately unpriced until then."""
    assert cost_usd("claude-haiku-4-5-20251001", 1_000_000, 0) == pytest.approx(1.00)
    assert cost_usd("gemini-3.1-flash-lite", 1_000_000, 0) == pytest.approx(0.25)
    assert cost_usd("gemini-3.1-flash-lite", 0, 1_000_000) == pytest.approx(1.50)
    assert cost_usd("gemini-3.5-flash", 1_000_000, 1_000_000) == pytest.approx(10.50)


def test_cost_is_none_for_unpriced_models_never_guessed():
    """An unlisted model records null, not an extrapolation from a similar one."""
    assert cost_usd("gemini-9-hypothetical", 1_000_000, 1_000_000) is None
    assert cost_usd("", 100, 100) is None


def test_reasoning_tokens_are_not_billed_twice(suite):
    """LangChain reports reasoning as a breakdown of output_tokens, not in addition.

    Adding reasoning_tokens on top would inflate a thinking-heavy episode's cost.
    """
    task = suite["pipeline-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution))
    expected = cost_usd(rec.agent_model, rec.input_tokens, rec.output_tokens)
    assert rec.cost_usd == pytest.approx(expected)


# ------------------------------------------------------------------ persistence


def test_records_round_trip_through_jsonl(tmp_path, suite):
    """`arh metrics --from results/raw/` must reload exactly what was written."""
    task = suite["orders-b05-t1"]
    writer = EpisodeWriter(tmp_path / "episodes.jsonl")
    written = [run_episode(task, ReplayModel(task.solution), k_index=k) for k in range(2)]
    for rec in written:
        writer.append(rec)

    loaded = read_records(tmp_path)
    assert len(loaded) == 2
    assert [r.model_dump() for r in loaded] == [r.model_dump() for r in written]


def test_completed_ids_make_a_campaign_resumable(tmp_path, suite):
    task = suite["orders-b05-t1"]
    writer = EpisodeWriter(tmp_path / "episodes.jsonl")
    rec = run_episode(task, ReplayModel(task.solution), k_index=3)
    writer.append(rec)
    assert rec.episode_id in writer.completed_ids()
    assert EpisodeWriter(tmp_path / "other.jsonl").completed_ids() == set()


def test_episode_ids_separate_conditions(suite):
    """pass^k must never collapse two conditions into one task's outcome list."""
    task = suite["files-b05-t1"]
    ids = {
        run_episode(task, ReplayModel(task.solution), k_index=k, temperature=t,
                    perturbation=p).episode_id
        for k in (0, 1) for t in (0.0, 0.7) for p in ("none", "prompt")
    }
    assert len(ids) == 8


# ------------------------------------------------------------------ helpers


def test_args_hash_is_order_insensitive_but_value_sensitive():
    assert args_hash({"a": 1, "b": 2}) == args_hash({"b": 2, "a": 1})
    assert args_hash({"a": 1}) != args_hash({"a": 2})


def test_yaml_rendering_is_parseable_and_differs_from_json():
    result = {"ok": True, "result": {"table": "g1a", "rows": 12}}
    assert render_observation(result, "json") == json.dumps(result, sort_keys=True)
    rendered = render_observation(result, "yaml")
    assert "ok: true" in rendered and "table: " in rendered
    assert rendered != render_observation(result, "json")


# ---------------------------------------------------------------- timeouts


def test_deadline_latches_once_expired():
    from arh.agent.graph import Deadline

    never = Deadline(None)
    assert never.check() is False and never.expired is False

    immediate = Deadline(-1)          # already spent
    assert immediate.check() is True
    assert immediate.expired is True
    assert immediate.check() is True, "the reason must survive later checks"


def test_episode_budget_scales_with_the_step_allowance():
    """A flat budget is either useless at b05 or fires spuriously at b40 — and a
    spurious timeout is recorded as an agent failure."""
    from arh.config import EPISODE_TIMEOUT_FLOOR_S
    from arh.runner.episode import episode_budget_s

    short, long = episode_budget_s(int(2.5 * 5)), episode_budget_s(int(2.5 * 40))
    assert short >= EPISODE_TIMEOUT_FLOOR_S
    assert long > short * 3, "a b40 episode needs far more clock than a b05 one"


def test_slow_agent_is_labelled_timeout_not_checker_failed(suite, monkeypatch):
    """The failure mode existed in the schema but was never assigned anywhere.

    An episode that ran out of wall clock did not fail its checker — it never got
    to finish — and mislabelling it would file a harness/latency problem under
    agent unreliability.
    """
    import arh.runner.episode as episode_mod

    monkeypatch.setattr(episode_mod, "episode_budget_s", lambda max_steps: 0.0)

    task = suite["pipeline-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution))

    assert rec.failure_mode == "timeout"
    assert rec.success is False, "CLAUDE.md scores a timeout as a failed episode"
    assert "wall clock exceeded" in (rec.error_detail or "")


def test_timeout_notes_when_the_state_was_actually_correct(suite, monkeypatch):
    """If the clock expires on an episode whose final state passes, say so.

    Recording it as a plain loss would file a harness artefact under agent
    unreliability with nothing in the record to show it.
    """
    import arh.runner.episode as episode_mod

    class _ExpiredButNeverInterrupts:
        """Lets the run finish, then reports the budget as spent."""

        budget_s = 42.0
        expired = True          # class attribute: __init__ must not shadow it

        def __init__(self, budget_s):
            pass

        def check(self):
            return False        # never cuts the loop short

    task = suite["files-b05-t1"]
    assert run_episode(task, ReplayModel(task.solution)).success is True   # control

    monkeypatch.setattr(episode_mod, "Deadline", _ExpiredButNeverInterrupts)
    rec = run_episode(task, ReplayModel(task.solution))

    assert rec.failure_mode == "timeout"
    assert rec.success is False
    assert "satisfied the checker despite the timeout" in (rec.error_detail or "")


def test_timeout_stops_the_loop_rather_than_running_to_the_step_limit(suite, monkeypatch):
    import arh.runner.episode as episode_mod

    monkeypatch.setattr(episode_mod, "episode_budget_s", lambda max_steps: 0.0)
    task = suite["pipeline-b10-t1"]
    rec = run_episode(task, ReplayModel(task.solution))

    assert rec.failure_mode == "timeout"
    assert rec.n_actions < task.bucket, "the deadline should cut the run short"


# ------------------------------------------------- parallel tool calls per turn


class _BatchingModel:
    """Requests several tools in one turn, as Gemini does unless constrained.

    `PARALLEL_TOOL_CALLS=False` is a system-prompt request, not an API guarantee —
    Gemini has no `disable_parallel_tool_use` — so the recorder has to survive a
    model that ignores it.
    """

    def __init__(self, script, per_turn=2, tokens=(10, 5)):
        self.script = list(script)
        self.per_turn = per_turn
        self.tokens = tokens
        self.cursor = 0
        self.turns = 0

    def bind_tools(self, tools):
        return self

    def _usage(self):
        return {"input_tokens": self.tokens[0], "output_tokens": self.tokens[1],
                "total_tokens": sum(self.tokens), "output_token_details": {"reasoning": 0}}

    def invoke(self, messages, *args, **kwargs):
        last = messages[-1] if messages else None
        if isinstance(last, HumanMessage) and "0-100 scale" in str(last.content):
            return AIMessage(content="90", usage_metadata=self._usage())
        batch = self.script[self.cursor:self.cursor + self.per_turn]
        self.cursor += self.per_turn
        if not batch:
            return AIMessage(content="all done", usage_metadata=self._usage())
        self.turns += 1
        return AIMessage(
            content="",
            tool_calls=[{"name": s["tool"], "args": dict(s["args"]),
                         "id": f"call_{uuid.uuid4().hex[:8]}"} for s in batch],
            usage_metadata=self._usage(),
        )


@pytest.mark.parametrize("per_turn", [1, 2, 3, 5])
def test_every_executed_tool_call_is_recorded(suite, per_turn):
    """The trajectory must match what the environment actually did.

    The recorder used to log only `ai.tool_calls[0]` while `tool_node` executed
    every call, so a batched turn mutated the environment twice and recorded one
    action. Invisible, because the episode still passed its checker — while
    n_actions, tool_sequence, and hence C_traj_d / C_traj_s / C_res were wrong.
    """
    task = suite["pipeline-b05-t1"]
    model = _BatchingModel(task.solution, per_turn=per_turn)
    rec = run_episode(task, model)

    assert rec.success is True, rec.checker_failures
    assert rec.n_actions == task.bucket
    assert rec.tool_sequence == [s["tool"] for s in task.solution]


def test_api_calls_counts_turns_not_records(suite):
    """A batched turn yields several records but was one billed API call.

    Counting records would overstate spend and mislead the quota projection, which
    is what schedules the whole campaign.
    """
    task = suite["pipeline-b10-t1"]
    model = _BatchingModel(task.solution, per_turn=5)
    rec = run_episode(task, model)

    # 10 actions in batches of 5 = 2 tool turns, + the final answer + confidence.
    assert model.turns == 2
    assert rec.n_actions == 10
    assert rec.api_calls == model.turns + 2
    assert rec.api_calls < rec.n_actions, "batching means fewer calls than actions"


def test_batched_turn_bills_its_tokens_once(suite):
    """Tokens belong to the turn, not the call: attributing them per call would
    multiply a batched episode's recorded cost."""
    task = suite["pipeline-b05-t1"]
    rec = run_episode(task, _BatchingModel(task.solution, per_turn=5, tokens=(10, 5)))

    tool_steps = [s for s in rec.steps if s.tool is not None]
    assert len(tool_steps) == 5
    assert sum(1 for s in tool_steps if s.model_call) == 1, "one turn, one billed call"
    assert sum(s.input_tokens for s in tool_steps) == 10, "not 5 x 10"
    assert all(s.input_tokens == 0 for s in tool_steps if not s.model_call)


def test_batched_errors_all_reach_error_count(suite):
    """Errors from dropped calls used to vanish from error_count, which feeds C_res."""
    task = suite["pipeline-b05-t1"]
    bogus = [{"tool": "load_dataset", "args": {"source": f"nope{i}", "dest": "x"}}
             for i in range(4)]
    rec = run_episode(task, _BatchingModel(bogus, per_turn=4))

    assert rec.error_count == 4, "every failed call in the batch must be counted"
    assert rec.success is False
