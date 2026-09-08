"""Task, ToolSpec and Checker schemas.

A Checker is a declarative list of assertions over the final environment
snapshot — exact and deterministic, no LLM judging. The same assertion
machinery is reused by the Phase 5 step verifier for state invariants.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

PARAPHRASES_PATH = Path(__file__).parent / "perturb" / "paraphrases.json"

_MISSING = object()


class ToolSpec(BaseModel):
    """LLM-facing tool description (bound to the model in Phase 2)."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema for the arguments object


def make_spec(name: str, description: str, arg_types: dict[str, Any]) -> ToolSpec:
    """Build a ToolSpec from a {arg_name: json_type} shorthand; all args required."""
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {a: {"type": t} for a, t in arg_types.items()},
            "required": list(arg_types),
        },
    )


class StateAssertion(BaseModel):
    """One exact check against the final state snapshot.

    `path` is a list of dict keys walked from the snapshot root (list form so
    keys may contain '/', '.', etc.).
    """

    path: list[str]
    op: Literal["eq", "exists", "not_exists", "contains"]
    value: Any = None

    def resolve(self, state: dict) -> Any:
        node: Any = state
        for key in self.path:
            if not isinstance(node, dict) or key not in node:
                return _MISSING
            node = node[key]
        return node

    def holds(self, state: dict) -> bool:
        node = self.resolve(state)
        if self.op == "exists":
            return node is not _MISSING
        if self.op == "not_exists":
            return node is _MISSING
        if node is _MISSING:
            return False
        if self.op == "eq":
            return node == self.value
        if self.op == "contains":
            return isinstance(node, (list, str)) and self.value in node
        raise ValueError(f"unknown op {self.op!r}")


class Checker(BaseModel):
    """All assertions must hold. check() is the task's binary outcome."""

    assertions: list[StateAssertion]

    def check(self, state: dict) -> bool:
        return all(a.holds(state) for a in self.assertions)

    def failures(self, state: dict) -> list[str]:
        return [
            f"{'/'.join(a.path)} [{a.op}]" for a in self.assertions if not a.holds(state)
        ]


class Task(BaseModel):
    task_id: str
    domain: Literal["pipeline", "files", "orders"]
    bucket: int  # nominal horizon: required tool steps (5|10|20|40)
    variant: int  # 1..3; smoke config uses variant 1 only
    seed: int  # seeds the episode environment (and task generation)
    instruction: str
    paraphrases: list[str] = Field(default_factory=list)  # frozen in paraphrases.json
    # Same recipe, decomposition withheld — the `goal` arm. Rendered at build
    # time like `instruction`, not committed to disk: it is derived from the
    # templates, so freezing it would just be a staleness trap.
    goal_instruction: str = ""
    tool_whitelist: list[str]
    min_steps: int  # == bucket; length of the canonical solution
    checker: Checker
    solution: list[dict]  # canonical trace [{tool, args}]; ground truth, never shown to the agent


@functools.lru_cache
def load_paraphrases() -> dict[str, list[str]]:
    """Committed, frozen paraphrases ({task_id: [p1, p2, p3]}); {} if not yet built."""
    if not PARAPHRASES_PATH.exists():
        return {}
    return json.loads(PARAPHRASES_PATH.read_text())


def apply_solution(env, solution: list[dict]) -> list[dict]:
    """Run a trace against an environment, returning per-step results."""
    return [env.call(step["tool"], step["args"]) for step in solution]
