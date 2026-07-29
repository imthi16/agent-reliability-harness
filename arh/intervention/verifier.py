"""Step-level verification for the Phase 5 intervention.

**The invariant this module exists to guarantee: the verifier never sees ground
truth.** It is constructed from the domain and the instruction the agent itself
was given — never from a `Task`, and so never from `task.solution`,
`task.checker` or `task.min_steps`. That is not a stylistic preference. A
verifier holding the canonical trace would be an oracle: it could reject any
deviation from the solution and drive the agent down the correct path, and the
resulting pass^k gain would measure the oracle, not the intervention. The
experiment would be worthless and the worthlessness would be invisible in the
output. `tests/test_intervention.py` pins this behaviourally — an agent that
stops early still fails with the intervention on, because nothing in this module
can know how many steps the task needed.

What is left to check without ground truth is what an external reviewer could
see over the agent's shoulder:

1. `tool_error` — the call came back `ok: false`. Cheap, exact, and the dominant
   signal in practice: the pilot episodes averaged 5-9 failed tool calls each.
2. `no_progress` — a state-mutating call reported success but left the
   environment byte-identical. A wasted step, and usually a misconception about
   what the tool does.
3. `model_rubric` — the judgment-based residue, delegated to VERIFIER_MODEL with
   a yes/no rubric over (instruction, action, result). Off by default: it costs
   one extra model call per verified step, which the free-tier quota cannot
   absorb, and CLAUDE.md restricts it to steps that are inherently judgmental.

Read-only tools are exempt from check 2 by construction — reading state is
supposed to leave it unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Tools that only observe. Everything else in a domain's whitelist mutates, so a
# successful call that changes nothing is a wasted step. Derived from the tool
# semantics in agent/tools.py, not from any task's solution.
READ_ONLY_TOOLS: dict[str, frozenset[str]] = {
    "pipeline": frozenset({"get_table"}),
    "files": frozenset({"read_file", "grep_file", "list_dir"}),
    "orders": frozenset({"find_customer", "list_products", "get_order"}),
}

RUBRIC_PROMPT = """You are verifying one step of an agent working on this task:

--- TASK ---
{instruction}
--- END TASK ---

The agent just called the tool `{tool}` with arguments:
{args}

The tool returned:
{result}

Is this action consistent with making correct progress on the task?
Answer on the first line with exactly YES or NO. If NO, add a second line
naming what is wrong with the action, in one sentence. Do not suggest a fix.
"""


@dataclass(frozen=True)
class StepVerdict:
    """The outcome of verifying one step."""

    ok: bool
    check: str              # which check decided: pass|tool_error|no_progress|model_rubric
    reason: str | None = None   # one line, injected verbatim on retry (error localization)
    used_model: bool = False


PASS = StepVerdict(ok=True, check="pass")


class StepVerifier:
    """Verifies one agent step at a time. Holds no task ground truth.

    Args:
        domain: selects the read-only tool set.
        instruction: the instruction the agent was given — the same text, so the
            verifier knows no more about the goal than the agent does.
        model: an object with `.invoke(messages) -> AIMessage`, or None. Only
            consulted when `use_model` is on.
        use_model: enable the judgment-based rubric (extra model call per step).
    """

    def __init__(
        self,
        domain: str,
        instruction: str,
        *,
        model: Any | None = None,
        use_model: bool = False,
    ) -> None:
        self.domain = domain
        self.instruction = instruction
        self.model = model
        self.use_model = use_model and model is not None
        self.n_checks = 0
        self.n_model_calls = 0

    def mutates(self, tool: str) -> bool:
        return tool not in READ_ONLY_TOOLS.get(self.domain, frozenset())

    def verify(
        self,
        tool: str,
        args: dict,
        result: dict,
        *,
        before: dict,
        after: dict,
    ) -> StepVerdict:
        """Check the postconditions of one executed tool call.

        `before`/`after` are `env.checkpoint()` values taken either side of the
        call — full internal state, so a mutation anywhere is visible.
        """
        self.n_checks += 1

        if not result.get("ok"):
            return StepVerdict(
                ok=False,
                check="tool_error",
                reason=f"the call to `{tool}` failed: {result.get('error')}",
            )

        if self.mutates(tool) and before == after:
            return StepVerdict(
                ok=False,
                check="no_progress",
                reason=(f"the call to `{tool}` reported success but changed nothing "
                        f"in the environment, so the step made no progress"),
            )

        if self.use_model:
            return self._rubric(tool, args, result)

        return PASS

    def _rubric(self, tool: str, args: dict, result: dict) -> StepVerdict:
        """Ask VERIFIER_MODEL yes/no. A verifier error is never a step failure."""
        from langchain_core.messages import HumanMessage

        prompt = RUBRIC_PROMPT.format(
            instruction=self.instruction,
            tool=tool,
            args=args,
            result=str(result)[:1500],
        )
        try:
            reply = self.model.invoke([HumanMessage(prompt)])
            self.n_model_calls += 1
        except Exception:
            # The verifier failing tells us nothing about the agent's step.
            # Passing the step is the only safe default: rejecting it would
            # charge the agent for the harness's outage.
            return StepVerdict(ok=True, check="model_rubric_unavailable")

        text = str(reply.content).strip()
        first, _, rest = text.partition("\n")
        if first.strip().upper().startswith("NO"):
            detail = rest.strip() or "the verifier judged this step inconsistent with the task"
            return StepVerdict(ok=False, check="model_rubric",
                               reason=detail.splitlines()[0], used_model=True)
        return StepVerdict(ok=True, check="model_rubric", used_model=True)
