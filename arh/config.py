"""Central configuration. Model strings and run parameters live here and only here."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# The provider SDKs read credentials from os.environ, which pydantic-settings does not
# populate — load .env into the process environment before any client is constructed.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BUCKETS = [5, 10, 20, 40]
DOMAINS = ["pipeline", "files", "orders"]
VARIANTS = [1, 2, 3]
FAULT_RATE = 0.15  # per-step transient-failure probability under the R_fault perturbation
MAX_STEP_FACTOR = 2.5  # max agent steps = MAX_STEP_FACTOR * bucket


class Settings(BaseSettings):
    """Model strings and run parameters. Nothing outside this module names a model.

    Defaults target `google` because the T0/T7 sampling conditions require a model
    that honours `temperature` — see PROVIDER_MODELS below.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    arh_provider: Literal["google", "anthropic"] = "google"  # ARH_PROVIDER env var
    agent_model: str = ""  # AGENT_MODEL env var; "" -> provider default
    verifier_model: str = ""  # VERIFIER_MODEL env var; "" -> provider default
    arh_budget_usd: float = 5.0  # ARH_BUDGET_USD env var: hard cost cap per campaign
    arh_config: Literal["smoke", "full"] = "smoke"  # ARH_CONFIG env var

    def models(self) -> tuple[str, str]:
        """(agent_model, verifier_model), env overrides winning over provider defaults."""
        agent, verifier = PROVIDER_MODELS[self.arh_provider]
        return self.agent_model or agent, self.verifier_model or verifier


# (agent-under-test, verifier) per provider. The agent model must be cheap enough for
# K repeated runs and must honour `temperature`, or the T0-vs-T7 condition collapses:
# gemini-3.6-flash silently ignores sampling parameters, gemini-3.5-flash honours them.
# Free-tier quota is per model, so the agent model is chosen for quota as well as
# capability: gemini-3.5-flash allows only 20 requests/day, which one pilot exhausts.
# gemini-3.1-flash-lite honours temperature and has a workable allowance.
PROVIDER_MODELS: dict[str, tuple[str, str]] = {
    "google": ("gemini-3.1-flash-lite", "gemini-3.5-flash"),
    "anthropic": ("claude-haiku-4-5-20251001", "claude-sonnet-4-6"),
}

# Models that accept `temperature` and silently discard it. Using one as the agent
# under test collapses the T0 condition into T7 and erases the
# stochastic-vs-systematic split the whole study rests on — and nothing errors:
# the API returns 200 and only a LangChain UserWarning ("uses fixed sampling
# defaults; the sampling parameter(s) temperature will be ignored") reveals it.
#
# Each entry was verified against the live API by sampling one prompt at T=0.0 and
# T=1.8. `gemini-3.5-flash-lite` was added 2026-07-29: it has its own free-tier
# daily pool, which makes it precisely the model one reaches for when the agent
# model's quota is exhausted, and switching to it would have invalidated both
# sampling conditions without a single error. `tests/test_config.py` fails if any
# of these becomes the agent model.
TEMPERATURE_IGNORING_MODELS: tuple[str, ...] = (
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

# Free-tier Gemini allows 20 requests/minute (observed: RESOURCE_EXHAUSTED naming
# `generate_content_free_tier_requests, limit: 20`). Every model call in an episode
# counts, so a bucket-40 episode alone is ~42 calls. Pace below the limit rather than
# relying on retries: an un-paced campaign spends its wall clock in backoff, and a
# mid-episode 429 corrupts the episode into a provider_error rather than a real outcome.
REQUESTS_PER_SECOND = 0.30      # ~18/min, just under the observed ceiling
MAX_PROVIDER_RETRIES = 6        # transient 429/5xx only; not agent-visible

# There is a *second*, harder ceiling: a per-day cap. Read verbatim off a live 429
# for gemini-3.1-flash-lite on 2026-07-29:
#
#   quotaId:     GenerateRequestsPerDayPerProjectPerModel-FreeTier
#   quotaValue:  500
#
# Three consequences, none of them obvious from the error text:
#   - The 429's `retryDelay` says ~6s, which is a lie for this quota — the pool
#     refills at midnight Pacific, not in six seconds. Retrying is pointless and
#     `MAX_PROVIDER_RETRIES` above will simply burn the retry budget.
#   - It is per *model*, so the verifier model draws from its own 500. Only the
#     agent-under-test's pool bounds the campaign, and the agent model cannot be
#     swapped mid-study without invalidating every episode already collected.
#   - The smoke study needs ~5,700 calls at observed rates, i.e. ~12 sittings.
#     This is why `arh campaign` walks all arms in one sitting and why
#     scripts/daily_campaign.sh exists: a single-arm command wastes whatever is
#     left of the 500 when that arm completes.
FREE_TIER_REQUESTS_PER_DAY = 500

# Timeouts. Without these an episode can hang forever on one unanswered HTTP call,
# which since the campaign runs unattended from cron means a whole sitting stalls
# silently: no progress, no error, no log line.
#
# Both budgets are set from measured latency, not taste. Across the first 16 real
# episodes, wall time per model call was 3.4-6.9s (the rate limiter alone forces
# 3.3s of it), and the slowest whole episode was 187s.
#
#   REQUEST_TIMEOUT_S       one model call. ~13x the worst observed call.
#   EPISODE_TIMEOUT_PER_CALL_S  the per-call allowance in the episode deadline;
#                           ~3x the worst realistic case (a b40 episode spending
#                           its full 100-step budget at 7s/call is ~700s, against
#                           a ~2060s deadline).
#
# Generous on purpose. A timeout is recorded as a *failed episode* (CLAUDE.md), so
# a tight budget would manufacture agent failures out of network latency — the
# same class of contamination as recording a quota error as an agent outcome. At
# these margins a timeout means something genuinely pathological, and the campaign
# prints a warning whenever one occurs.
REQUEST_TIMEOUT_S = 90
EPISODE_TIMEOUT_PER_CALL_S = 20
EPISODE_TIMEOUT_FLOOR_S = 120

# Measured over the first 9 real episodes (gemini-3.1-flash-lite, buckets 5-20):
# the agent takes ~2x the canonical action count, recovering from 5-9 failed tool
# calls per episode. Campaign planning must use this, not the canonical path, or a
# multi-day free-tier schedule is off by nearly half. Re-measure if the agent model,
# thinking level, or tool schemas change.
OBSERVED_CALL_MULTIPLIER = 1.8

# Gemini 3.x reasons by default and bills the thinking tokens. Thinking makes the agent
# under test stronger, which suppresses the pass^k collapse the harness exists to measure,
# so the level is an explicit experimental knob rather than a library default.
THINKING_LEVEL = "low"

# The Gemini models emit several tool calls per turn unless constrained. One tool call per
# step keeps `min_steps == bucket` meaningful and keeps trajectory sequences comparable
# across runs (C_traj_d / C_traj_s), so the agent loop forces sequential calls.
PARALLEL_TOOL_CALLS = False


@dataclass(frozen=True)
class RunPlan:
    """What a named config ('smoke' / 'full') actually runs."""

    name: str
    k_runs: int
    temperatures: tuple[float, ...]
    variants: tuple[int, ...]  # task variants included (1..3)


PLANS: dict[str, RunPlan] = {
    "smoke": RunPlan(name="smoke", k_runs=4, temperatures=(0.7,), variants=(1,)),
    "full": RunPlan(name="full", k_runs=8, temperatures=(0.0, 0.7), variants=(1, 2, 3)),
}

# The sampling condition the headline reliability profile is computed at.
#
# `full` runs T0 *and* T7 by design, and the two are different populations: T0 vs
# T7 is what separates stochastic from systematic unreliability, which is the
# whole reason both are run. So the profile has to name one of them. Pooling them
# would report a pass^k, C_out and P_brier belonging to neither condition, and
# nothing in the output would say so.
#
# 0.7 rather than 0.0 because every episode collected so far is at 0.7: pinning
# the canonical condition to the other value would silently redefine what the
# already-published numbers mean. The T0 arm is reported beside it, not merged
# into it (`sampling_regimes` in metrics.json).
PROFILE_TEMPERATURE = 0.7


@functools.lru_cache
def get_settings() -> Settings:
    return Settings()
