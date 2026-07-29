"""The agent under test: a raw StateGraph ReAct loop.

Deliberately not `langgraph.prebuilt` — deprecated in 1.x, and the harness needs
a per-step hook the prebuilt loop does not expose.

The model is injected rather than constructed here so the same graph runs under
a real provider and under the scripted replay model in tests. That is what lets
the whole runner be exercised without spending a token.

Gemini constraint: `AIMessage` objects are kept whole in state. Gemini 3.x
rejects any history whose `functionCall` parts lack their `thoughtSignature`,
and langchain-google-genai round-trips those only on the original message
object. Never rebuild a tool call from (name, args).
"""

from __future__ import annotations

import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from arh.agent.tools import TOOL_SPECS
from arh.runner.record import StepRecord, args_hash

# The observation encoding is the R_struct perturbation, so it is owned by
# perturb/structural.py rather than by the graph. Re-exported here because the
# graph is where observations are rendered.
from arh.tasks.perturb.structural import render_observation  # noqa: E402  (re-export)

__all__ = ["AgentState", "StepRecorder", "build_agent", "initial_messages",
           "langchain_tools", "render_observation"]

SYSTEM_PROMPT = """You are operating a {domain} environment through the tools provided.

Rules:
- Use ONLY the provided tools. Never invent results or claim an action you did not take.
- Take exactly one action at a time and read its result before deciding the next.
- Tool results are returned as {fmt}. A result with "ok": false means the call failed —
  read the error and correct your next call.
- Work through the numbered goals in order. Names, paths and values must match the
  instruction exactly; approximations count as failures.
- When every goal is complete, reply with a short plain-text confirmation and no tool call.
"""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    n_calls: int


class Deadline:
    """A run-level wall clock for one episode.

    Checked between steps rather than enforced by interrupting a call: cancelling
    a provider request mid-flight would leave the episode's token accounting
    incomplete, and the tokens were billed either way. Combined with the client's
    own per-request timeout, the worst case is bounded at
    `budget_s + REQUEST_TIMEOUT_S`.

    `monotonic` rather than `perf_counter` because this is a duration against a
    wall-clock budget that may span a suspend, and monotonic is the clock that
    keeps counting across one.
    """

    def __init__(self, budget_s: float | None) -> None:
        self.budget_s = budget_s
        self.started = time.monotonic()
        self.expired = False

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started

    def check(self) -> bool:
        """True once the budget is spent. Latches, so the reason survives."""
        if self.budget_s is not None and self.elapsed_s > self.budget_s:
            self.expired = True
        return self.expired


def langchain_tools(domain: str) -> list[dict]:
    """TOOL_SPECS rendered as LangChain tool dicts for `bind_tools`."""
    return [
        {"name": s.name, "description": s.description, "parameters": s.parameters}
        for s in TOOL_SPECS[domain]
    ]


class StepRecorder:
    """Collects the trajectory as the graph runs.

    One StepRecord per model call: the tool it invoked (or None for a final
    answer), the outcome of that call, its latency and its tokens. With parallel
    tool calls disabled this is 1:1 with agent steps, which is what keeps
    `n_actions` comparable to a task's `min_steps`.
    """

    def __init__(self) -> None:
        self.steps: list[StepRecord] = []
        self._pending: StepRecord | None = None

    def open_step(self, ai: AIMessage, latency_s: float) -> None:
        usage = ai.usage_metadata or {}
        call = ai.tool_calls[0] if ai.tool_calls else None
        self._pending = StepRecord(
            index=len(self.steps),
            tool=call["name"] if call else None,
            args_hash=args_hash(call["args"]) if call else None,
            ok=True,
            latency_s=latency_s,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            reasoning_tokens=(usage.get("output_token_details") or {}).get("reasoning", 0),
        )
        if call is None:
            self.close_step(ok=True)

    def close_step(self, *, ok: bool, error: str | None = None,
                   fault_injected: bool = False, executed: bool = True) -> None:
        if self._pending is None:
            return
        self._pending.ok = ok
        self._pending.error = error
        self._pending.fault_injected = fault_injected
        self._pending.executed = executed
        self.steps.append(self._pending)
        self._pending = None

    def flush(self) -> None:
        """Persist a step whose tool call was decided but never executed.

        Happens at the step limit: the model call was made and billed, so
        dropping it would understate cost and the budget guard.
        """
        self.close_step(ok=True, executed=False)

    @property
    def n_model_calls(self) -> int:
        return len(self.steps) + (1 if self._pending else 0)


def build_agent(
    model: Any,
    env: Any,
    *,
    domain: str,
    max_steps: int,
    recorder: StepRecorder,
    obs_format: str = "json",
    fault_env: bool = False,
    intervention: Any | None = None,
    deadline: Deadline | None = None,
) -> Any:
    """Compile the ReAct graph for one episode.

    `model` must already have tools bound and must return an AIMessage from
    `.invoke(messages)`. `env` is the per-episode sandbox (or a FaultyEnv
    wrapper); it is never reset inside the graph.

    `intervention` is a Phase-5 `RollbackPolicy` or None. Passing None yields the
    control arm, and it is the *same* `agent_node` and `tool_node` either way —
    the arms must differ only by the intervention, or the before/after comparison
    measures an accidental edit instead.
    """

    def agent_node(state: AgentState) -> dict:
        started = time.perf_counter()
        ai = model.invoke(state["messages"])
        recorder.open_step(ai, time.perf_counter() - started)
        return {"messages": [ai], "n_calls": state["n_calls"] + 1}

    def tool_node(state: AgentState) -> dict:
        ai = state["messages"][-1]
        out: list[ToolMessage] = []
        for call in ai.tool_calls:
            if intervention is not None:
                intervention.before_call()
            result = env.call(call["name"], call["args"])
            injected = fault_env and not result["ok"] and "503" in str(result.get("error", ""))
            recorder.close_step(
                ok=bool(result["ok"]),
                error=None if result["ok"] else str(result.get("error")),
                fault_injected=injected,
            )
            if intervention is not None:
                intervention.after_call(call["name"], call["args"], result)
            out.append(ToolMessage(
                content=render_observation(result, obs_format),
                tool_call_id=call["id"],
                name=call["name"],
            ))
        return {"messages": out}

    def verify_node(state: AgentState) -> dict:
        """Phase 5 only: gate the executed step, rolling back if it failed."""
        return intervention.after_step(list(state["messages"]))

    def route(state: AgentState) -> str:
        ai = state["messages"][-1]
        if not getattr(ai, "tool_calls", None):
            return END                      # final answer
        if deadline is not None and deadline.check():
            return END                      # timeout; caller labels the failure
        if state["n_calls"] > max_steps:
            return END                      # step_limit; caller labels the failure
        return "tools"
        # `max_steps` caps *executed actions*, not model calls: buckets are defined
        # in required tool-steps, so the budget must be comparable to task.min_steps.
        # The call that trips the limit is still recorded (unexecuted) for its tokens.

    def route_verify(state: AgentState) -> str:
        # Both arms keep the same max_steps, so retries are spent out of the same
        # action budget. The intervention has to pay for itself.
        if intervention.exhausted:
            return END                      # verifier_exhausted; caller labels it
        if deadline is not None and deadline.check():
            return END                      # rollback retries are on the clock too
        return "agent"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    if intervention is None:
        graph.add_edge("tools", "agent")
    else:
        graph.add_node("verify", verify_node)
        graph.add_edge("tools", "verify")
        graph.add_conditional_edges("verify", route_verify, {"agent": "agent", END: END})
    return graph.compile()


def initial_messages(task: Any, instruction: str, obs_format: str = "json") -> list[AnyMessage]:
    return [
        SystemMessage(SYSTEM_PROMPT.format(domain=task.domain, fmt=obs_format.upper())),
        HumanMessage(instruction),
    ]
