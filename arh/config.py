"""Central configuration. Model strings and run parameters live here and only here."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BUCKETS = [5, 10, 20, 40]
DOMAINS = ["pipeline", "files", "orders"]
VARIANTS = [1, 2, 3]
FAULT_RATE = 0.15  # per-step transient-failure probability under the R_fault perturbation
MAX_STEP_FACTOR = 2.5  # max agent steps = MAX_STEP_FACTOR * bucket


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    agent_model: str = "claude-haiku-4-5-20251001"  # AGENT_MODEL env var
    verifier_model: str = "claude-sonnet-4-6"  # VERIFIER_MODEL env var
    arh_budget_usd: float = 5.0  # ARH_BUDGET_USD env var: hard cost cap per campaign
    arh_config: Literal["smoke", "full"] = "smoke"  # ARH_CONFIG env var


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


@functools.lru_cache
def get_settings() -> Settings:
    return Settings()
