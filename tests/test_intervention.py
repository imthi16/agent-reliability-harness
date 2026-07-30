"""Phase 5 gate: the intervention works, and it is not an oracle.

The second half of that sentence is the one that matters. An intervention with
access to `task.solution` could steer the agent down the canonical path and post
a large pass^k gain that means nothing. The controls here are built to catch
exactly that: a canonical trajectory must pass without a single rollback (no
false positives), and a trajectory that simply *stops early* must still fail
(nothing in the verifier can know the task needed more steps).

Everything runs on the scripted replay agent — no provider access, no tokens.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import add_messages

from arh.agent.replay import ReplayModel
from arh.agent.tools import make_env
from arh.intervention.checkpointer import EpisodeCheckpointer
from arh.intervention.rollback import (
    MAX_RETRIES_PER_STEP,
    RollbackPolicy,
    _prune_last_exchange,
)
from arh.intervention.verifier import StepVerdict, StepVerifier
from arh.metrics.aggregate import compare_arms, compute_metrics
from arh.runner.episode import run_episode
from arh.runner.record import EpisodeRecord
from arh.tasks import load_suite
from arh.tasks.perturb.faults import FAULT_MESSAGE, FaultyEnv

SMOKE_IDS = ["pipeline-b05-t1", "files-b05-t1", "orders-b05-t1"]


@pytest.fixture(scope="module")
def suite():
    return {t.task_id: t for t in load_suite()}


def _policy(domain="pipeline", seed=1, **kw):
    env = make_env(domain, seed)
    verifier = StepVerifier(domain, "some instruction", **kw)
    return env, RollbackPolicy(env, verifier, EpisodeCheckpointer("test-thread"))


# =================================================== env checkpoint / restore


@pytest.mark.parametrize("domain", ["pipeline", "files", "orders"])
def test_checkpoint_restore_roundtrip(domain):
    env = make_env(domain, 7)
    cp = env.checkpoint()
    before = env.snapshot()

    # Mutate through the public choke point, then undo it.
    mutations = {
        "pipeline": lambda: ("load_dataset",
                             {"source": sorted(env.state["sources"])[0], "dest": "tmp"}),
        "files": lambda: ("write_file", {"path": "/data/new.log", "content": "x"}),
        "orders": lambda: ("create_order", {"customer_id": "CUST-001"}),
    }
    tool, args = mutations[domain]()
    assert env.call(tool, args)["ok"] is True
    assert env.snapshot() != before

    env.restore(cp)
    assert env.snapshot() == before


def test_checkpoint_carries_state_snapshot_omits():
    """Rollback restores internal bookkeeping, which snapshot() deliberately hides."""
    env = make_env("orders", 3)
    cp = env.checkpoint()
    assert "next_order" in cp and "next_order" not in env.snapshot()

    first = env.call("create_order", {"customer_id": "CUST-001"})["result"]
    env.restore(cp)
    second = env.call("create_order", {"customer_id": "CUST-001"})["result"]
    # Same id after a rollback: the retry re-does the step rather than leaking a
    # consumed order number. A snapshot()-based restore would have skipped one.
    assert first["order_id"] == second["order_id"]


def test_files_checkpoint_is_json_safe():
    env = make_env("files", 2)
    cp = env.checkpoint()
    assert isinstance(cp["dirs"], list)          # a set would not serialise
    env.restore(cp)
    assert isinstance(env.state["dirs"], set)    # ...but the env needs one back


def test_rollback_does_not_rewind_the_fault_schedule():
    """Rewinding it would replay the same injected 503 forever."""
    env = FaultyEnv(make_env("pipeline", 5), episode_seed=5)
    cp = env.checkpoint()
    env.call("get_table", {"name": "nope"})
    before_index = env.step_index
    env.restore(cp)
    assert env.step_index == before_index


# ============================================================ the verifier


def test_verifier_flags_a_failed_call():
    verifier = StepVerifier("pipeline", "instruction")
    verdict = verifier.verify("load_dataset", {}, {"ok": False, "error": "no such source 'x'"},
                              before={}, after={})
    assert verdict.ok is False
    assert verdict.check == "tool_error"
    assert "no such source" in verdict.reason


def test_verifier_flags_a_mutation_that_changed_nothing():
    verifier = StepVerifier("pipeline", "instruction")
    state = {"tables": {"a": []}}
    verdict = verifier.verify("load_dataset", {}, {"ok": True, "result": {}},
                              before=state, after=state)
    assert verdict.ok is False
    assert verdict.check == "no_progress"


def test_verifier_exempts_read_only_tools_from_no_progress():
    """Reading is supposed to leave the world alone."""
    verifier = StepVerifier("files", "instruction")
    state = {"files": {}}
    verdict = verifier.verify("read_file", {}, {"ok": True, "result": {"content": "x"}},
                              before=state, after=state)
    assert verdict.ok is True
    assert verifier.mutates("read_file") is False
    assert verifier.mutates("write_file") is True


def test_verifier_passes_a_real_mutation():
    verifier = StepVerifier("pipeline", "instruction")
    verdict = verifier.verify("load_dataset", {}, {"ok": True, "result": {}},
                              before={"tables": {}}, after={"tables": {"a": []}})
    assert verdict.ok is True
    assert verifier.n_model_calls == 0      # deterministic path costs nothing


class _RubricModel:
    """Stands in for VERIFIER_MODEL."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return AIMessage(content=self.reply)


def test_model_rubric_rejects_with_its_own_reason():
    model = _RubricModel("NO\nthe filter used the wrong column")
    verifier = StepVerifier("pipeline", "instruction", model=model, use_model=True)
    verdict = verifier.verify("filter_rows", {}, {"ok": True, "result": {}},
                              before={"t": 0}, after={"t": 1})
    assert verdict.ok is False
    assert verdict.check == "model_rubric"
    assert verdict.reason == "the filter used the wrong column"
    assert verifier.n_model_calls == 1


def test_model_rubric_outage_passes_the_step():
    """A verifier outage is a harness failure; charging the agent for it would
    manufacture unreliability that the agent did not cause."""
    verifier = StepVerifier("pipeline", "i", model=_RubricModel(RuntimeError("503")),
                            use_model=True)
    verdict = verifier.verify("filter_rows", {}, {"ok": True, "result": {}},
                              before={"t": 0}, after={"t": 1})
    assert verdict.ok is True
    assert verdict.check == "model_rubric_unavailable"


# ========================================================== the checkpointer


def test_checkpointer_returns_the_latest_good_state():
    env = make_env("pipeline", 1)
    cp = EpisodeCheckpointer("ep-1")
    cp.save(0, env)
    env.call("load_dataset", {"source": sorted(env.state["sources"])[0], "dest": "one"})
    cp.save(1, env)
    env.call("filter_rows", {"src": "one", "dest": "two", "column": "amount",
                             "op": "gte", "value": 0})

    assert cp.latest()[0] == 1
    assert cp.restore_into(env) == 1
    assert "two" not in env.state["tables"]      # the unverified step is gone
    assert "one" in env.state["tables"]          # the verified one survives
    cp.close()


def test_checkpointer_reports_nothing_when_no_step_has_passed():
    cp = EpisodeCheckpointer("empty")
    assert cp.latest() is None
    assert cp.restore_into(make_env("pipeline", 1)) is None
    cp.close()


def test_checkpointer_persists_to_a_file(tmp_path):
    db = tmp_path / "nested" / "ck.sqlite"
    env = make_env("files", 4)
    with EpisodeCheckpointer("ep-file", db) as cp:
        cp.save(3, env)
    assert db.exists()
    with EpisodeCheckpointer("ep-file", db) as reopened:
        step, state = reopened.latest()
    assert step == 3
    assert state == env.checkpoint()


# ============================================================ message pruning


def _exchange(ok: bool):
    """A realistic (instruction, tool call, tool result) history with real ids."""
    msgs = add_messages([], [HumanMessage("do the task")])
    msgs = add_messages(msgs, [AIMessage(
        content="", tool_calls=[{"name": "load_dataset",
                                "args": {"source": "nope", "dest": "x"}, "id": "c1"}])])
    body = '{"ok": true}' if ok else '{"ok": false, "error": "no such source"}'
    return add_messages(msgs, [ToolMessage(content=body, tool_call_id="c1",
                                           name="load_dataset")])


def test_prune_removes_the_call_and_its_result_together():
    """Half a pair is worse than none: Gemini 3.x rejects a functionCall whose
    thoughtSignature or response is missing."""
    msgs = _exchange(ok=False)
    removals = _prune_last_exchange(list(msgs))

    assert len(removals) == 2
    assert all(isinstance(m, RemoveMessage) for m in removals)
    remaining = add_messages(msgs, removals)
    assert [type(m).__name__ for m in remaining] == ["HumanMessage"]


def test_prune_refuses_when_a_message_cannot_be_addressed():
    """No id means no RemoveMessage; leaving the pair intact beats splitting it."""
    ai = AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "c1"}])
    tool = ToolMessage(content="{}", tool_call_id="c1", name="t")
    ai.id = None
    tool.id = "tm-1"
    assert _prune_last_exchange([HumanMessage("x"), ai, tool]) == []


def test_prune_ignores_a_final_answer_turn():
    msgs = add_messages([], [HumanMessage("go"), AIMessage(content="all done")])
    assert _prune_last_exchange(list(msgs)) == []


# ======================================================== the rollback policy


def test_failed_step_rolls_back_prunes_and_localizes():
    env, policy = _policy()
    msgs = _exchange(ok=False)

    policy.before_call()
    env.call("load_dataset", {"source": "nope", "dest": "x"})   # fails, changes nothing
    policy.after_call("load_dataset", {"source": "nope", "dest": "x"},
                      {"ok": False, "error": "no such source 'nope'"})
    delta = policy.after_step(list(msgs))

    assert policy.stats.n_rollbacks == 1
    assert policy.stats.n_messages_pruned == 2
    hint = delta["messages"][-1]
    assert isinstance(hint, HumanMessage)
    assert "Step 1 failed verification" in hint.content
    assert "no such source 'nope'" in hint.content   # localization comes from the verifier
    assert "Retry differently" in hint.content
    assert policy.verified_steps == 0


def test_rollback_undoes_the_bad_mutation():
    """A verifier that rejects a step must leave no trace of it in the world."""
    env = make_env("pipeline", 1)
    source = sorted(env.state["sources"])[0]

    class RejectSecond(StepVerifier):
        def verify(self, tool, args, result, *, before, after):
            return StepVerdict(ok=True, check="pass") if args.get("dest") == "good" \
                else StepVerdict(ok=False, check="stub", reason="rejected on purpose")

    policy = RollbackPolicy(env, RejectSecond("pipeline", "i"),
                            EpisodeCheckpointer("roll"))

    for dest in ("good", "bad"):
        policy.before_call()
        result = env.call("load_dataset", {"source": source, "dest": dest})
        policy.after_call("load_dataset", {"source": source, "dest": dest}, result)
        policy.after_step([])

    assert policy.verified_steps == 1
    assert "good" in env.state["tables"]
    assert "bad" not in env.state["tables"]


def test_policy_gives_up_after_max_retries():
    env, policy = _policy()
    for _ in range(MAX_RETRIES_PER_STEP + 1):
        policy.before_call()
        policy.after_call("load_dataset", {}, {"ok": False, "error": "boom"})
        policy.after_step(list(_exchange(ok=False)))

    assert policy.exhausted is True
    assert policy.stats.n_rollbacks == MAX_RETRIES_PER_STEP
    assert policy.stats.exhausted_at_step == 1


def test_retry_budget_is_per_step_not_per_episode():
    """One rollback at step 1 must not shorten the allowance at step 2."""
    env, policy = _policy()

    def attempt(ok: bool):
        policy.before_call()
        policy.after_call("load_dataset", {"d": ok},
                          {"ok": True, "result": {}} if ok else {"ok": False, "error": "e"})
        # A passing step needs a visible mutation, so fake one via the env.
        if ok:
            env.call("load_dataset", {"source": sorted(env.state["sources"])[0],
                                      "dest": f"t{policy.verified_steps}"})
        policy.after_step([])

    attempt(False)                      # burn one retry at step 1
    attempt(True)                       # step 1 finally passes
    assert policy.verified_steps == 1
    for _ in range(MAX_RETRIES_PER_STEP):
        attempt(False)                  # step 2 gets its own full allowance
    assert policy.exhausted is False


# ================================================= end-to-end, through run_episode


@pytest.mark.parametrize("task_id", SMOKE_IDS)
def test_canonical_trajectory_triggers_no_rollback(suite, task_id):
    """The no-false-positive control. A correct agent must not be interrupted."""
    task = suite[task_id]
    rec = run_episode(task, ReplayModel(task.solution), intervention=True)

    assert rec.success is True, rec.checker_failures
    assert rec.n_rollbacks == 0
    assert rec.n_verified_steps == task.min_steps
    assert rec.n_verifier_checks == task.min_steps
    assert rec.n_verifier_model_calls == 0      # deterministic checks only by default
    assert rec.n_actions == task.bucket


@pytest.mark.parametrize("task_id", SMOKE_IDS)
def test_intervention_cannot_rescue_an_agent_that_stops_early(suite, task_id):
    """**The oracle control.** The verifier holds no ground truth, so it cannot
    know the task needed one more step — and must not turn this into a pass."""
    task = suite[task_id]
    rec = run_episode(task, ReplayModel(task.solution[:-1]), intervention=True)

    assert rec.success is False
    assert rec.failure_mode == "checker_failed"
    assert rec.n_rollbacks == 0


def test_permanently_broken_step_ends_as_verifier_exhausted(suite):
    task = suite["pipeline-b05-t1"]
    doomed = [{"tool": "load_dataset", "args": {"source": "no_such_q9", "dest": "x"}}]
    rec = run_episode(task, ReplayModel(doomed + task.solution, max_retries=99),
                      intervention=True)

    assert rec.success is False
    assert rec.failure_mode == "verifier_exhausted"
    assert rec.n_rollbacks == MAX_RETRIES_PER_STEP
    assert rec.n_verified_steps == 0


def test_an_exhausted_episode_records_why_not_just_that_it_happened(suite):
    """`verifier_exhausted` must state its cause on the record.

    The first 16 real intervention episodes (every pipeline task, 0/16) carried
    `n_rollbacks=2` and `error_detail=None`, so the arm's dominant failure was
    uninterpretable from the dataset — diagnosing it meant re-reading `steps` by
    hand. `RollbackPolicy.stats` had held the reasons all along; nothing persisted
    them. This is the harness's *own* failure mode, so an unexplained one is the
    least acceptable kind, and the arm costs ~1800 calls to produce.
    """
    task = suite["pipeline-b05-t1"]
    doomed = [{"tool": "load_dataset", "args": {"source": "no_such_q9", "dest": "x"}}]
    rec = run_episode(task, ReplayModel(doomed + task.solution, max_retries=99),
                      intervention=True)

    assert rec.exhausted_at_step == 1
    # One per rollback, plus the decisive rejection that was never retried.
    assert len(rec.rollback_reasons) == rec.n_rollbacks + 1
    assert rec.rollback_reasons[-1].startswith("step 1 [tool_error] EXHAUSTED:")
    # The verifier's text, not merely the check name: 'tool_error' alone cannot
    # separate a bad argument name from a legitimately failing sensible call.
    assert "no_such_q9" in rec.rollback_reasons[-1], rec.rollback_reasons
    assert rec.error_detail == rec.rollback_reasons[-1]


def test_intervention_recovers_from_injected_faults(suite):
    """Under R_fault the rollback path actually fires and the episode survives."""
    task = suite["pipeline-b10-t1"]
    rec = run_episode(task, ReplayModel(task.solution), perturbation="fault",
                      intervention=True)

    assert rec.n_rollbacks >= 1
    assert rec.success is True
    assert any(s.fault_injected for s in rec.steps)
    assert any(FAULT_MESSAGE in (s.error or "") for s in rec.steps)


class _ProgressingLooper:
    """Never finishes, but every call is a real mutation the verifier accepts.

    Drives the intervention arm all the way to `max_steps`, which is where the
    graph's recursion budget binds. `LoopingModel` cannot do this job: repeating
    one identical call trips `no_progress` and exhausts the retries in 3 steps.
    """

    def __init__(self) -> None:
        self.n = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, *args, **kwargs):
        last = messages[-1] if messages else None
        if isinstance(last, HumanMessage) and "0-100 scale" in str(last.content):
            return AIMessage(content="50", usage_metadata={
                "input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
        self.n += 1
        return AIMessage(
            content="",
            tool_calls=[{"name": "write_file",
                         "args": {"path": f"/data/f{self.n}.txt", "content": "x"},
                         "id": f"c{self.n}"}],
            usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )


@pytest.mark.parametrize("intervention", [False, True])
def test_step_limit_is_reached_before_the_recursion_limit(suite, intervention):
    """The intervention adds a third node per step, so the graph's recursion
    budget has to grow with it.

    Sized for the control arm, the treated arm raises GraphRecursionError instead
    of hitting `step_limit`. That surfaces as `provider_error`, which the
    orchestrator *discards* — so the treated arm would quietly lose exactly its
    floundering episodes and post a better pass^k than it earned.
    """
    task = suite["files-b40-t1"]
    rec = run_episode(task, _ProgressingLooper(), intervention=intervention)

    assert rec.failure_mode == "step_limit", rec.error_detail
    assert rec.error_detail is None
    assert rec.n_actions == int(2.5 * task.bucket)


def test_control_arm_graph_is_unchanged_by_the_intervention_code(suite):
    """intervention=False must behave exactly as it did in Phase 2."""
    task = suite["files-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution), intervention=False)

    assert rec.success is True
    assert rec.intervention is False
    assert (rec.n_rollbacks, rec.n_verifier_checks, rec.n_verified_steps) == (0, 0, 0)


def test_episode_ids_separate_the_two_arms(suite):
    task = suite["orders-b05-t1"]
    control = run_episode(task, ReplayModel(task.solution), intervention=False)
    treated = run_episode(task, ReplayModel(task.solution), intervention=True)
    assert control.episode_id != treated.episode_id
    assert control.episode_id.endswith("|base") and treated.episode_id.endswith("|iv")


# ==================================================== arm separation in metrics


def _rec(task_id="t1", *, k=0, success=True, intervention=False, bucket=5, **kw):
    return EpisodeRecord(
        episode_id=f"{task_id}|k{k}|{'iv' if intervention else 'base'}",
        task_id=task_id, domain="pipeline", bucket=bucket, variant=1, seed=1,
        k_index=k, temperature=0.7, success=success, intervention=intervention, **kw,
    )


def test_baseline_profile_excludes_intervention_episodes():
    """The leak this guards against is silent: mixing the arms would report one
    averaged pass^k and call it the baseline."""
    control = [_rec(k=k, success=False) for k in range(4)]
    treated = [_rec(k=k, success=True, intervention=True) for k in range(4)]

    m = compute_metrics(control + treated)
    assert m["n_baseline_episodes"] == 4
    assert m["pass_k"]["1"] == 0.0            # the control's number, undiluted


# ---------------------------------------------------- declared post-hoc variant


def test_preregistered_arm_keeps_its_episode_id_suffix():
    """`|iv` must not move. 22 pre-registered episodes are already on disk.

    Renaming the suffix would make every one of them look pending, re-spending
    ~1100 free-tier calls — several days at 500/day — to reproduce data we have.
    """
    from arh.runner.episode import episode_id
    task = load_suite()[0]

    pre = episode_id(task, 0, 0.7, "none", True, "pruned")
    post = episode_id(task, 0, 0.7, "none", True, "localized")

    assert pre.endswith("|iv")
    assert episode_id(task, 0, 0.7, "none", True) == pre, "'pruned' must be the default"
    assert post != pre, "the arms must not collide, or the second runs nothing"
    assert episode_id(task, 0, 0.7, "none", False).endswith("|base")


def test_localized_variant_quotes_the_failed_arguments_back():
    """The one thing the post-hoc arm changes.

    The pre-registered hint names only what was *expected*, which is why all 16
    real pipeline episodes retried a byte-identical call: the pruned AIMessage was
    the only record of what the agent actually passed.
    """
    from arh.intervention.rollback import LOCALIZED_RETRY_HINT, RETRY_HINT

    args = {"src": "sales_q1", "colum": "amount"}   # note the typo'd key
    localized = LOCALIZED_RETRY_HINT.format(
        step=2, reason="the call failed: invalid arguments", tool="filter_rows", args=args)
    pruned = RETRY_HINT.format(step=2, reason="the call failed: invalid arguments")

    assert "colum" in localized, "the agent must be able to see its own mistake"
    assert "filter_rows" in localized
    assert "colum" not in pruned, "the pre-registered arm must stay as registered"


def test_both_variants_still_prune_the_failed_turn(suite):
    """The post-hoc arm relaxes *localization*, not pruning.

    If it also stopped pruning it would be a different experiment — the
    self-conditioning control (2509.09677) would be gone and the comparison would
    no longer isolate one change.
    """
    task = suite["pipeline-b05-t1"]
    doomed = [{"tool": "load_dataset", "args": {"source": "no_such_q9", "dest": "x"}}]

    recs = {v: run_episode(task, ReplayModel(doomed + task.solution, max_retries=99),
                           intervention=True, intervention_variant=v)
            for v in ("pruned", "localized")}

    for variant, rec in recs.items():
        assert rec.n_rollbacks == MAX_RETRIES_PER_STEP, variant
        assert rec.intervention_variant == variant
    assert recs["pruned"].episode_id != recs["localized"].episode_id


def test_an_unknown_variant_fails_loudly():
    """A typo'd arm name must not silently run the pre-registered mechanism and
    then be reported as the post-hoc one."""
    from arh.intervention.checkpointer import EpisodeCheckpointer
    from arh.intervention.rollback import RollbackPolicy
    from arh.intervention.verifier import StepVerifier

    env = make_env("pipeline", 1)
    with pytest.raises(ValueError, match="unknown intervention variant"):
        RollbackPolicy(env, StepVerifier("pipeline", "do it"),
                       EpisodeCheckpointer("e1", None), variant="localised")  # en-GB typo


def test_compare_arms_never_pools_the_two_variants():
    """Blending them would report an effect belonging to neither mechanism.

    The pre-registered arm scores 0/16 on pipeline; the post-hoc arm exists to fix
    exactly that. Pooling produces a middling number with no mechanism behind it
    and nothing in the output disclosing the mix.
    """
    control = [_rec(k=k, success=True) for k in range(4)]
    pruned = [_rec(k=k, intervention=True, success=False) for k in range(4)]
    localized = [_rec(k=k, intervention=True, success=True,
                      intervention_variant="localized") for k in range(4)]

    pre = compare_arms(control + pruned + localized, "pruned")
    post = compare_arms(control + pruned + localized, "localized")

    assert pre["intervention"]["accuracy"] == 0.0, "the failing arm must stay failing"
    assert post["intervention"]["accuracy"] == 1.0, "the fixed arm must stay fixed"
    assert (pre["variant"], pre["preregistered"]) == ("pruned", True)
    assert (post["variant"], post["preregistered"]) == ("localized", False)
    assert compare_arms(control + pruned) is not None
    assert compare_arms(control + localized, "pruned") is None, (
        "absent variant must report None, not silently borrow the other arm"
    )


def test_compare_arms_is_none_before_the_experiment_runs():
    assert compare_arms([_rec(k=k) for k in range(4)]) is None


def test_compare_arms_reports_the_paired_delta():
    # 4 cells; control passes 1, intervention passes 3.
    control = [_rec(k=k, success=(k == 0)) for k in range(4)]
    treated = [_rec(k=k, success=(k != 3), intervention=True) for k in range(4)]

    c = compare_arms(control + treated)
    assert c["n_paired_cells"] == 4
    assert c["control"]["accuracy"] == 0.25
    assert c["intervention"]["accuracy"] == 0.75
    assert c["delta"]["accuracy_points"] == pytest.approx(50.0)
    assert c["k_max_comparable"] is True


def test_compare_arms_drops_cells_only_one_arm_ran():
    """An intervention arm that only finished the easy cells must not be compared
    against a control arm that ran everything."""
    control = [_rec("easy", k=0), _rec("hard", k=0, success=False)]
    treated = [_rec("easy", k=0, intervention=True)]

    c = compare_arms(control + treated)
    assert c["n_paired_cells"] == 1
    assert c["unpaired_episodes_excluded"] == {"control_only": 1, "intervention_only": 0}
    assert c["control"]["accuracy"] == 1.0      # 'hard' excluded, not counted as a loss


def test_compare_arms_carries_the_cost_overhead():
    control = [_rec(k=k, input_tokens=100, output_tokens=20) for k in range(2)]
    treated = [_rec(k=k, intervention=True, input_tokens=200, output_tokens=40,
                    n_rollbacks=1) for k in range(2)]

    delta = compare_arms(control + treated)["delta"]
    assert delta["cost_multiple_tokens"] == pytest.approx(2.0)


def test_robustness_never_mixes_arms(suite):
    """A treated episode landing in the baseline bucket would inflate the
    denominator of every robustness ratio."""
    from arh.metrics.robustness import robustness_profile

    records = [
        _rec(k=0, success=True),
        _rec(k=1, success=False),
        _rec(k=0, success=True, intervention=True),   # must not raise Acc_baseline
        _rec(k=2, success=True, perturbation="fault"),
        _rec(k=3, success=False, perturbation="fault"),
    ]
    profile = robustness_profile(records)
    assert profile["R_fault_detail"]["acc_baseline"] == 0.5
    assert profile["R_fault"] == pytest.approx(1.0)
