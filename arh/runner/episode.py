"""Run one (task, seed, condition) -> EpisodeRecord.

The single place an episode's outcome is decided. Success is the task's own
deterministic checker over the final environment snapshot — never a model
judgement, never a heuristic over the transcript.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from arh.agent import confidence as confidence_mod
from arh.agent.graph import (
    Deadline,
    StepRecorder,
    build_agent,
    initial_messages,
    langchain_tools,
)
from arh.agent.tools import make_env
from arh.config import (
    EPISODE_TIMEOUT_FLOOR_S,
    EPISODE_TIMEOUT_PER_CALL_S,
    MAX_STEP_FACTOR,
    PARALLEL_TOOL_CALLS,
    THINKING_LEVEL,
    get_settings,
)
from arh.intervention.checkpointer import EpisodeCheckpointer
from arh.intervention.rollback import RollbackPolicy
from arh.intervention.verifier import StepVerifier
from arh.runner.record import EpisodeRecord, StepRecord, git_sha
from arh.runner.tracing import trace_episode
from arh.tasks.perturb.faults import FaultyEnv
from arh.tasks.perturb.structural import obs_format_for
from arh.tasks.schema import Task

PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    # (input, output) USD per million tokens.
    #
    # Anthropic figures are from the published price list. Gemini figures were
    # read from ai.google.dev/gemini-api/docs/pricing on 2026-07-29 — the
    # **standard tier, text** rates, which is what this harness uses (no batch,
    # no flex, no priority; no audio input).
    #
    # An unlisted model still records cost_usd=None rather than a guess: CLAUDE.md
    # forbids estimated metric values and cost feeds C_res. Token counts are always
    # recorded, so adding a price recomputes historical cost retroactively — which
    # is exactly what happened here for the 16 episodes collected before this.
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),      # agent under test
    "gemini-3.5-flash": (1.50, 9.00),           # verifier
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3-flash-preview": (0.50, 3.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Episode cost, or None for a model with no verified price.

    `output_tokens` already includes Gemini's billed thinking tokens — LangChain
    reports reasoning under `output_token_details.reasoning` as a *breakdown* of
    the output total, not in addition to it. `reasoning_tokens` is recorded
    separately for analysis and must not be added here, or a thinking-heavy
    episode is billed twice.
    """
    price = PRICES_USD_PER_MTOK.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def episode_id(task: Task, k_index: int, temperature: float,
               perturbation: str, intervention: bool,
               intervention_variant: str = "pruned") -> str:
    """Deterministic id, so a resumed campaign can skip completed work.

    The pre-registered intervention keeps the bare `iv` suffix it has always had.
    That is load-bearing, not cosmetic: 22 `|iv` episodes are already on disk, and
    renaming the suffix would make every one of them look pending and re-spend
    ~1100 calls to reproduce data we have. Only the post-hoc variant adds a tag.
    """
    if intervention:
        arm = "iv" if intervention_variant == "pruned" else f"iv{intervention_variant[:3]}"
    else:
        arm = "base"
    return f"{task.task_id}|k{k_index}|t{temperature}|{perturbation}|{arm}"


def episode_budget_s(max_steps: int) -> float:
    """Wall-clock budget for one episode, scaled to its step allowance.

    A b40 task is legitimately ~5x slower than a b05 one, so a flat budget would
    either be useless for the short buckets or fire spuriously on the long ones —
    and a spurious timeout is recorded as an agent failure.
    """
    return max(EPISODE_TIMEOUT_FLOOR_S, EPISODE_TIMEOUT_PER_CALL_S * (max_steps + 3))


def episode_seed(task: Task, k_index: int) -> int:
    """Environment seed. Constant across k so repeats differ only by sampling."""
    return task.seed


def run_episode(
    task: Task,
    model: Any,
    *,
    k_index: int = 0,
    temperature: float = 0.7,
    perturbation: str = "none",
    wording_index: int = 0,
    intervention: bool = False,
    intervention_variant: str = "pruned",
    obs_format: str | None = None,
    elicit_confidence: bool = True,
    verifier_model: Any | None = None,
    checkpoint_db: Any | None = None,
) -> EpisodeRecord:
    """Execute one episode end to end and return its record.

    `model` is any object exposing `.invoke(messages) -> AIMessage`; tools are
    bound here so the caller cannot forget the task's whitelist.

    `intervention=True` adds the Phase-5 checkpoint/rollback policy. Everything
    else about the episode — env, seed, instruction, step budget, model — is held
    identical, so the arms differ only by the intervention. `verifier_model`
    enables the verifier's judgment-based rubric; without it verification is
    entirely deterministic and costs no extra model calls.
    """
    settings = get_settings()
    agent_model, _ = settings.models()

    seed = episode_seed(task, k_index)
    base_env = make_env(task.domain, seed)
    env = FaultyEnv(base_env, episode_seed=seed) if perturbation == "fault" else base_env

    if perturbation == "prompt" and 1 <= wording_index <= len(task.paraphrases):
        instruction = task.paraphrases[wording_index - 1]
    elif perturbation == "goal" and task.goal_instruction:
        # Same recipe and the same checker; the step-by-step decomposition is
        # withheld, so the agent must plan. This is the only arm with real
        # per-step uncertainty — see wordings.GOAL_SEGMENTS.
        instruction = task.goal_instruction
    else:
        instruction = task.instruction

    # The perturbation decides the observation encoding. Leaving these
    # independent meant `perturbation="struct"` rendered JSON like every other
    # arm, so R_struct measured nothing and reported 1.0. An explicit
    # `obs_format` still wins, for tests that exercise a format directly.
    if obs_format is None:
        obs_format = obs_format_for(perturbation)

    bound = model.bind_tools(langchain_tools(task.domain)) if hasattr(model, "bind_tools") else model
    recorder = StepRecorder()
    max_steps = int(MAX_STEP_FACTOR * task.bucket)

    eid = episode_id(task, k_index, temperature, perturbation, intervention,
                     intervention_variant)
    policy = None
    checkpointer = None
    if intervention:
        # The verifier is constructed from the domain and the instruction the
        # agent was given — never from `task`. It must not be able to read
        # task.solution / task.checker / task.min_steps, or it becomes an oracle
        # and the measured gain is meaningless. See intervention/verifier.py.
        verifier = StepVerifier(
            task.domain, instruction,
            model=verifier_model, use_model=verifier_model is not None,
        )
        checkpointer = EpisodeCheckpointer(eid, checkpoint_db)
        policy = RollbackPolicy(env, verifier, checkpointer,
                                variant=intervention_variant)

    deadline = Deadline(episode_budget_s(max_steps))
    graph = build_agent(
        bound, env,
        domain=task.domain,
        max_steps=max_steps,
        recorder=recorder,
        obs_format=obs_format,
        fault_env=(perturbation == "fault"),
        intervention=policy,
        deadline=deadline,
    )

    # LangGraph's recursion limit counts *node visits*, not agent steps, so it has
    # to scale with the nodes per step: agent -> tools (-> verify). Sizing it for
    # the control arm and reusing it for the intervention arm silently converts a
    # step-limit failure into a GraphRecursionError, which `run_episode` labels
    # `provider_error` and the orchestrator then *discards* — dropping precisely
    # the floundering episodes from the treated arm and flattering the
    # intervention. Bounded by max_steps+1 agent visits (see `route`), plus slack.
    nodes_per_step = 3 if policy is not None else 2
    recursion_limit = nodes_per_step * (max_steps + 2) + 10

    started = time.perf_counter()
    failure_mode = None
    error_detail: str | None = None
    final_state: dict | None = None
    sha = git_sha()
    trace_kwargs = dict(
        config=settings.arh_config, temperature=temperature, perturbation=perturbation,
        intervention=intervention, intervention_variant=intervention_variant,
        git_sha=sha, task_id=task.task_id, bucket=task.bucket,
        seed=seed, k_index=k_index,
        metadata={"agent_model": agent_model, "thinking_level": THINKING_LEVEL},
    )
    with trace_episode(**trace_kwargs) as trace:
        try:
            final_state = graph.invoke(
                {"messages": initial_messages(task, instruction, obs_format), "n_calls": 0},
                {"recursion_limit": recursion_limit, "tags": trace.tags,
                 "run_name": f"{task.task_id}|k{k_index}"},
            )
        except Exception as exc:                  # provider outage, transport error
            failure_mode = "provider_error"
            error_detail = f"{type(exc).__name__}: {exc}"
            recorder.close_step(ok=False, error=error_detail)

    recorder.flush()                              # keep the tokens of an unexecuted last call
    wall_time_s = time.perf_counter() - started
    snapshot = env.snapshot()
    checker_passed = task.checker.check(snapshot)

    if failure_mode is None and deadline.expired:
        # Established before `success`, not after: CLAUDE.md scores a timeout as a
        # failed episode, and `success` is gated on `failure_mode is None`, so
        # labelling it later would leave a timed-out episode recorded as a pass.
        failure_mode = "timeout"
        error_detail = (f"episode wall clock exceeded {deadline.budget_s:.0f}s "
                        f"after {recorder.n_model_calls} model calls")
        if checker_passed:
            # Effectively impossible at a ~3x margin, but if the final state really
            # was correct, say so rather than silently recording a loss.
            error_detail += " (final state satisfied the checker despite the timeout)"

    success = checker_passed and failure_mode is None
    checker_failures = [] if checker_passed else task.checker.failures(snapshot)

    if failure_mode is None and not success:
        if policy is not None and policy.exhausted:
            # Checked before step_limit: retries are spent from the same budget,
            # so an exhausted episode is usually also at the limit, and the
            # verifier is the more specific cause.
            failure_mode = "verifier_exhausted"
            # `error_detail` was None on every exhausted episode, which is the one
            # failure mode the harness itself causes and so the one that most needs
            # a stated cause. Carry the decisive verdict.
            if error_detail is None and policy.stats.rollback_reasons:
                error_detail = policy.stats.rollback_reasons[-1]
        elif recorder.n_model_calls >= max_steps:
            failure_mode = "step_limit"
        elif not recorder.steps or all(s.tool is None for s in recorder.steps):
            failure_mode = "no_tool_calls"
        else:
            failure_mode = "checker_failed"

    steps: list[StepRecord] = list(recorder.steps)
    c_i = None
    if elicit_confidence and final_state is not None:
        try:
            c_i, reply = confidence_mod.elicit(bound, final_state["messages"])
            usage = reply.usage_metadata or {}
            steps.append(StepRecord(
                index=len(steps), tool=None, args_hash=None, ok=True,
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                reasoning_tokens=(usage.get("output_token_details") or {}).get("reasoning", 0),
            ))
        except Exception:                          # confidence is diagnostic, not the outcome
            c_i = None

    totals_in = sum(s.input_tokens for s in steps)
    totals_out = sum(s.output_tokens for s in steps)

    stats = policy.stats if policy is not None else None
    if checkpointer is not None:
        checkpointer.close()

    return EpisodeRecord.from_steps(
        steps,
        episode_id=eid,
        task_id=task.task_id,
        domain=task.domain,
        bucket=task.bucket,
        variant=task.variant,
        seed=seed,
        k_index=k_index,
        temperature=temperature,
        perturbation=perturbation,
        wording_index=wording_index,
        intervention=intervention,
        intervention_variant=intervention_variant,
        provider=settings.arh_provider,
        agent_model=agent_model,
        thinking_level=THINKING_LEVEL,
        success=success,
        confidence=c_i,
        failure_mode=failure_mode,
        checker_failures=checker_failures,
        error_detail=error_detail,
        wall_time_s=wall_time_s,
        cost_usd=cost_usd(agent_model, totals_in, totals_out),
        n_rollbacks=stats.n_rollbacks if stats else 0,
        n_verifier_checks=stats.n_verifier_checks if stats else 0,
        n_verifier_model_calls=stats.n_verifier_model_calls if stats else 0,
        n_verified_steps=stats.n_verified_steps if stats else 0,
        rollback_reasons=list(stats.rollback_reasons) if stats else [],
        exhausted_at_step=stats.exhausted_at_step if stats else None,
        # Only populated when traces were actually sent. Stamping the (deterministic)
        # project name while tracing is off would point a reader at a project that
        # does not exist — worse than `null`.
        langsmith_project=trace.project,
        langsmith_run_id=trace.run_id,
        git_sha=sha,
    )
