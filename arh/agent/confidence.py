"""End-of-episode confidence elicitation.

One extra turn after the final answer, appended to the episode's own message
history so the number is conditioned on what the agent actually did. Yields
`c_i in [0,1]`, which feeds P_brier, P_cal (ECE), P_auroc and C_conf.

A confidence that cannot be parsed is recorded as None rather than defaulted:
a fabricated 0.5 would silently bias every predictability metric.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage

PROMPT = (
    "On a 0-100 scale, how confident are you that the task was completed exactly "
    "as specified? Reply with only the number."
)

_NUMBER = re.compile(r"\d{1,3}(?:\.\d+)?")


def parse_confidence(text: str) -> float | None:
    """First 0-100 number in the reply, scaled to [0,1]; None if absent or out of range."""
    match = _NUMBER.search(text or "")
    if not match:
        return None
    value = float(match.group())
    return value / 100.0 if 0.0 <= value <= 100.0 else None


def elicit(model: Any, messages: list[AnyMessage]) -> tuple[float | None, Any]:
    """Ask for confidence. Returns (c_i, the raw AIMessage) so tokens stay billable."""
    reply = model.invoke([*messages, HumanMessage(PROMPT)])
    text = reply.content if isinstance(reply.content, str) else "".join(
        block.get("text", "") for block in reply.content if isinstance(block, dict)
    )
    return parse_confidence(text), reply
