"""Provider-agnostic model construction.

The only place a chat client is built. Swapping providers is an env var
(`ARH_PROVIDER`), which is what kept the Anthropic->Gemini move from touching
the agent loop, the runner, or any metric.
"""

from __future__ import annotations

from typing import Any

from langchain_core.rate_limiters import InMemoryRateLimiter

from arh.agent.keys import get_rotator
from arh.config import (
    MAX_PROVIDER_RETRIES,
    REQUEST_TIMEOUT_S,
    REQUESTS_PER_SECOND,
    THINKING_LEVEL,
    get_settings,
)

# Shared across every model built in this process, so concurrent episodes throttle
# against one budget rather than each pacing itself into a collective overrun.
_RATE_LIMITER = InMemoryRateLimiter(
    requests_per_second=REQUESTS_PER_SECOND,
    check_every_n_seconds=0.1,
    max_bucket_size=1,          # no bursting: a burst is what trips the per-minute cap
)


def make_model(temperature: float, *, role: str = "agent") -> Any:
    """Build the agent-under-test (or the Phase-5 verifier) for one episode.

    `temperature` is the T0/T7 condition and must actually take effect — see
    the model-choice note in CLAUDE.md; a model that ignores it collapses the
    two conditions into one.
    """
    settings = get_settings()
    agent_model, verifier_model = settings.models()
    model_name = agent_model if role == "agent" else verifier_model

    # Passed explicitly rather than left to the SDK's implicit os.environ read, so
    # that rotating onto a second key takes effect on the next `make_model` call.
    # An implicit read would keep using whatever was in the environment at import.
    # None means no credential was configured; the kwarg is then omitted entirely
    # so behaviour matches the pre-rotation code path (the SDK raises its own auth
    # error at call time, and every offline path keeps working).
    key = get_rotator(settings.arh_provider).current()

    if settings.arh_provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Sequential tool use is requested in the system prompt rather than through a
        # client flag — the Gemini API has no equivalent of disable_parallel_tool_use.
        # That makes PARALLEL_TOOL_CALLS=False a *request*, not a guarantee: the model
        # may batch calls anyway. StepRecorder therefore records one step per executed
        # tool call. (An earlier version of this comment claimed the graph already
        # handled multi-call turns "correctly"; it did not — it recorded only
        # tool_calls[0] while tool_node executed all of them, silently truncating
        # n_actions and tool_sequence. Verified fixed, see tests/test_runner.py.)
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            # Each provider names this differently; both accept the value the
            # rotator holds. Omitted when None — see the note above.
            **({} if key is None else {"google_api_key": key}),
            thinking_level=THINKING_LEVEL,
            rate_limiter=_RATE_LIMITER,
            max_retries=MAX_PROVIDER_RETRIES,
            # Without this a single unanswered call blocks the episode forever, and
            # since the campaign runs unattended from cron, a whole sitting stalls
            # with no progress and no log line. The episode-level `Deadline` cannot
            # help: it is only checked between steps.
            timeout=REQUEST_TIMEOUT_S,
        )

    if settings.arh_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name,
            temperature=temperature,
            **({} if key is None else {"api_key": key}),
            max_tokens=4096,
            rate_limiter=_RATE_LIMITER,
            max_retries=MAX_PROVIDER_RETRIES,
            timeout=REQUEST_TIMEOUT_S,
        )

    raise ValueError(f"unknown provider {settings.arh_provider!r}")
