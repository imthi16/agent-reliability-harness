"""The intervention itself: verifier-gated rollback with pruning and localization.

One `RollbackPolicy` per episode. The agent loop calls three hooks (see
`agent/graph.py`), and everything the intervention does happens in them, so the
control arm runs *the same* agent and tool nodes with `intervention=None`. That
matters more than it looks: if the two arms had separate graphs, any later edit
to one would silently confound the before/after comparison this phase exists to
produce.

On a failed step the policy does four things, each traceable to a paper:

1. **Restore** the environment to the last verified checkpoint. Without this the
   agent retries on top of corrupted state and the retry cannot succeed.
2. **Prune** the failed attempt from the message history — whole
   `AIMessage`/`ToolMessage` pair, never half of one. Two constraints coincide
   here: 2509.09677 (self-conditioning: a model shown its own past error keeps
   making it) and the Gemini 3.x requirement that every historical `functionCall`
   carry its `thoughtSignature`, which a partial prune would strip.
3. **Localize** the error: one injected line naming which step failed and why,
   from the verifier rather than from the agent. Tyen et al. (2311.08516) —
   models can correct errors they cannot find, so the finding is external.
4. **Retry**, at most `MAX_RETRIES_PER_STEP` times. Then the episode ends as
   `verifier_exhausted` rather than looping.

Note that the *localization hints* are kept across retries of the same step even
though the failed attempts are pruned. They are not the agent's own reasoning —
they are external verifier output, which is the one thing 2310.01798 (LLMs
cannot self-correct unaided) says the retry needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage

from arh.intervention.checkpointer import EpisodeCheckpointer
from arh.intervention.verifier import StepVerdict, StepVerifier

MAX_RETRIES_PER_STEP = 2  # per CLAUDE.md; then the episode fails verifier_exhausted

RETRY_HINT = ("Step {step} failed verification: {reason}. "
              "The environment has been rolled back to before that step. Retry differently.")

# The post-hoc variant. Identical to RETRY_HINT except that it quotes back the call
# the agent actually made.
#
# Why a second variant exists at all: the pre-registered arm scored 0/16 on every
# `pipeline` task, and the cause was measured, not guessed — all 16 episodes retried
# a *byte-identical* failing call (matching `args_hash`) at T=0.7. Pruning removes
# the agent's own `AIMessage`, which is the only record of what arguments it passed,
# while the hint names only what was expected. The agent is asked to "retry
# differently" against a diff it cannot see, so it regenerates the same call.
#
# That is anti-self-conditioning (2509.09677) applied outside what motivates it.
# That result concerns *reasoning* errors, where re-reading a wrong chain entrenches
# it. A **schema** error is the inverse: the failed attempt is the one thing that
# identifies the fix. Quoting the arguments back is error localization in the sense
# of Tyen et al. (2311.08516) — external, factual, and about the action rather than
# the reasoning — so the pruning of the failed reasoning turn is still in force.
LOCALIZED_RETRY_HINT = (
    "Step {step} failed verification: {reason}. "
    "You called `{tool}` with these arguments: {args}. "
    "The environment has been rolled back to before that step. Retry differently.")

# Pre-registered vs declared post-hoc. Named rather than a bare bool so the arm a
# record came from is legible in the dataset years later.
INTERVENTION_VARIANTS = ("pruned", "localized")


@dataclass
class InterventionStats:
    """What the intervention did, for the cost/benefit side of the report."""

    n_verified_steps: int = 0
    n_rollbacks: int = 0
    n_verifier_checks: int = 0
    n_verifier_model_calls: int = 0
    n_messages_pruned: int = 0
    exhausted_at_step: int | None = None
    rollback_reasons: list[str] = field(default_factory=list)


class RollbackPolicy:
    """Per-episode intervention state machine.

    Args:
        env: the episode environment (or FaultyEnv wrapper) — rolled back in place.
        verifier: a `StepVerifier`; holds no ground truth by construction.
        checkpointer: durable env-state store, one thread per episode.
        max_retries: retries allowed per logical step.
    """

    def __init__(
        self,
        env: Any,
        verifier: StepVerifier,
        checkpointer: EpisodeCheckpointer,
        *,
        max_retries: int = MAX_RETRIES_PER_STEP,
        variant: str = "pruned",
    ) -> None:
        if variant not in INTERVENTION_VARIANTS:
            raise ValueError(f"unknown intervention variant {variant!r}; "
                             f"choose from {INTERVENTION_VARIANTS}")
        self.env = env
        self.verifier = verifier
        self.checkpointer = checkpointer
        self.max_retries = max_retries
        # Default is the pre-registered mechanism, so nothing silently switches arms.
        self.variant = variant
        self.stats = InterventionStats()
        self.exhausted = False

        self.verified_steps = 0
        self._retries: dict[int, int] = {}
        self._before: dict | None = None
        self._observed: tuple[str, dict, dict] | None = None

        # Checkpoint 0 is the pristine environment, so a step-1 failure has
        # somewhere to roll back to. Without it the first bad step is permanent.
        self.checkpointer.save(0, env)

    # ---------------------------------------------------------------- hooks

    def before_call(self) -> None:
        """Snapshot the environment immediately before a tool call runs."""
        self._before = self.env.checkpoint()

    def after_call(self, tool: str, args: dict, result: dict) -> None:
        """Stash what the call did, for the verify node to judge."""
        self._observed = (tool, args, result)

    def after_step(self, messages: list[Any]) -> dict:
        """Verify the step just executed; return the state delta for the graph.

        An empty delta means "carry on". A non-empty one carries the RemoveMessage
        deletions and the localization hint for a retry.
        """
        if self._observed is None:      # nothing executed; nothing to verify
            return {}

        tool, args, result = self._observed
        before = self._before if self._before is not None else {}
        verdict = self.verifier.verify(
            tool, args, result, before=before, after=self.env.checkpoint(),
        )
        self.stats.n_verifier_checks = self.verifier.n_checks
        self.stats.n_verifier_model_calls = self.verifier.n_model_calls
        self._observed = None

        if verdict.ok:
            return self._accept()
        return self._reject(verdict, messages, tool, args)

    # ------------------------------------------------------------- outcomes

    def _accept(self) -> dict:
        self.verified_steps += 1
        self.stats.n_verified_steps = self.verified_steps
        self._retries.pop(self.verified_steps - 1, None)
        self.checkpointer.save(self.verified_steps, self.env)
        return {}

    def _reject(self, verdict: StepVerdict, messages: list[Any],
                tool: str, args: dict) -> dict:
        step_no = self.verified_steps + 1
        used = self._retries.get(self.verified_steps, 0) + 1
        self._retries[self.verified_steps] = used

        if used > self.max_retries:
            # Out of retries for this step. Stop rather than loop: an episode that
            # cannot get past step N is a failure, and labelling it
            # `verifier_exhausted` keeps it distinguishable from a wrong answer.
            self.exhausted = True
            self.stats.exhausted_at_step = step_no
            # The verdict that ended the episode, recorded like the rollbacks but
            # explicitly marked: this attempt was NOT rolled back and retried, so
            # `len(rollback_reasons) == n_rollbacks + 1` on an exhausted episode.
            # Without it the decisive rejection is the one reason not written down.
            self.stats.rollback_reasons.append(
                f"step {step_no} [{verdict.check}] EXHAUSTED: {verdict.reason}")
            return {}

        self.checkpointer.restore_into(self.env)
        self.stats.n_rollbacks += 1
        # The reason text, not just the check name. `[tool_error]` alone cannot
        # distinguish "the agent passed the wrong argument names three times" from
        # "the agent chose a sensible tool that legitimately failed" — and those
        # call for opposite conclusions about the intervention.
        self.stats.rollback_reasons.append(
            f"step {step_no} [{verdict.check}] {verdict.reason}")

        removals = _prune_last_exchange(messages)
        self.stats.n_messages_pruned += len(removals)
        # The failed turn is pruned in BOTH variants — what differs is only whether
        # the arguments survive as an external, factual statement in the hint. The
        # message carrying them is a HumanMessage from the verifier, not the agent's
        # own reasoning turn, so self-conditioning on prior reasoning stays blocked.
        if self.variant == "localized":
            hint = LOCALIZED_RETRY_HINT.format(
                step=step_no, reason=verdict.reason, tool=tool, args=args)
        else:
            hint = RETRY_HINT.format(step=step_no, reason=verdict.reason)
        return {"messages": [*removals, HumanMessage(hint)]}


def _prune_last_exchange(messages: list[Any]) -> list[RemoveMessage]:
    """RemoveMessages for the trailing AIMessage + its ToolMessage results.

    Walks back over the trailing tool results and takes the `AIMessage` that
    requested them, so the pair is always removed whole. Removing the tool
    results alone would leave a `functionCall` with no response — which Gemini
    3.x rejects outright — and removing the AIMessage alone would orphan the
    responses. A message without an id cannot be addressed by `RemoveMessage`,
    so the prune stops rather than tearing a pair in half.
    """
    idx = len(messages) - 1
    tool_results: list[Any] = []
    while idx >= 0 and isinstance(messages[idx], ToolMessage):
        tool_results.append(messages[idx])
        idx -= 1
    if not tool_results:
        return []       # nothing was executed; a bare final-answer turn is not ours to cut
    if idx < 0 or not isinstance(messages[idx], AIMessage):
        return []
    if not getattr(messages[idx], "tool_calls", None):
        return []       # the results belong to some earlier turn; do not guess

    pair = [messages[idx], *tool_results]
    if any(getattr(m, "id", None) is None for m in pair):
        return []
    return [RemoveMessage(id=m.id) for m in pair]
