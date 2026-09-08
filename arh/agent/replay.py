"""A scripted stand-in for the model under test.

Replays a task's canonical solution as tool calls, so the entire runner —
graph wiring, step recording, checker, failure labelling, record assembly —
can be exercised deterministically and without an API key.

This is not a mock of the agent's *intelligence*; it is a known-good agent.
That makes it a control: an episode driven by the full canonical trace MUST
score success=1, and a truncated one MUST score 0. If either fails, the defect
is in the harness, not the model — which is exactly the confusion this repo
cannot afford when it later reports that a real model collapsed.

Records produced this way are also the committed fixtures that let CI recompute
metrics.json with no provider access.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

CONFIDENCE_MARKER = "0-100 scale"


class ReplayModel:
    """Emits `script` one tool call at a time, reacting to observed results.

    Args:
        script: [{"tool": str, "args": dict}], normally `task.solution`.
        max_retries: how many times to repeat a step whose call failed. Models
            a competent agent retrying a transient fault; needed to exercise the
            R_fault path.
        confidence: the 0-100 number returned at the confidence turn, or None to
            reply with prose (exercising the unparseable branch).
        tokens_per_call: synthetic usage, so token accounting is testable.
    """

    def __init__(
        self,
        script: list[dict],
        *,
        max_retries: int = 3,
        confidence: int | None = 90,
        tokens_per_call: tuple[int, int] = (100, 20),
    ) -> None:
        self.script = list(script)
        self.max_retries = max_retries
        self.confidence = confidence
        self.tokens_per_call = tokens_per_call
        self.cursor = 0
        self.calls = 0
        self._retries = 0

    # the runner calls .bind_tools(); the script already encodes valid calls
    def bind_tools(self, tools: list[dict]) -> ReplayModel:
        return self

    def _usage(self) -> dict:
        return {
            "input_tokens": self.tokens_per_call[0],
            "output_tokens": self.tokens_per_call[1],
            "total_tokens": sum(self.tokens_per_call),
            "output_token_details": {"reasoning": 0},
        }

    @staticmethod
    def _result_ok(content: Any) -> bool:
        """Read the ok flag from either observation format.

        Must stay format-agnostic: under the R_struct perturbation observations
        arrive as YAML, and a JSON-only reader would mistake every result for a
        failure and quietly turn a structural perturbation into a fault one.
        """
        try:
            return bool(json.loads(content).get("ok"))
        except (TypeError, ValueError):
            text = str(content)
            return '"ok":true' in text.replace(" ", "") or "ok:true" in text.replace(" ", "")

    def _message(self, content: str = "", tool_calls: list | None = None) -> AIMessage:
        self.calls += 1
        return AIMessage(content=content, tool_calls=tool_calls or [],
                         usage_metadata=self._usage())

    def invoke(self, messages: list[AnyMessage], *args: Any, **kwargs: Any) -> AIMessage:
        last = messages[-1] if messages else None

        if isinstance(last, HumanMessage) and CONFIDENCE_MARKER in str(last.content):
            return self._message(str(self.confidence) if self.confidence is not None
                                 else "I would rather not put a number on it.")

        if isinstance(last, ToolMessage):
            if self._result_ok(last.content):
                self.cursor += 1
                self._retries = 0
            elif self._retries < self.max_retries:
                self._retries += 1          # retry the same step
            else:
                self.cursor += 1            # give up; downstream state is now wrong
                self._retries = 0

        if self.cursor >= len(self.script):
            return self._message("All goals are complete.")

        step = self.script[self.cursor]
        return self._message(tool_calls=[{
            "name": step["tool"],
            "args": dict(step["args"]),
            "id": f"call_{uuid.uuid4().hex[:8]}",
        }])


class LoopingModel:
    """Never finishes: repeats one harmless call forever.

    Drives the `step_limit` failure mode, which is otherwise only reachable by
    paying a real model to flounder for 100 steps.
    """

    def __init__(self, tool: str, args: dict) -> None:
        self.tool, self.args = tool, args
        self.calls = 0

    def bind_tools(self, tools: list[dict]) -> LoopingModel:
        return self

    def invoke(self, messages: list[AnyMessage], *args: Any, **kwargs: Any) -> AIMessage:
        last = messages[-1] if messages else None
        if isinstance(last, HumanMessage) and CONFIDENCE_MARKER in str(last.content):
            return AIMessage(content="50", usage_metadata={
                "input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
        self.calls += 1
        return AIMessage(
            content="",
            tool_calls=[{"name": self.tool, "args": dict(self.args),
                         "id": f"call_{uuid.uuid4().hex[:8]}"}],
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
