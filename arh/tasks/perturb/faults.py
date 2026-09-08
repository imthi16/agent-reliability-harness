"""Transient-fault injection wrapper for R_fault.

Each tool call fails with probability FAULT_RATE, deterministically per
(episode_seed, step_index): the same episode replays the same faults. An
injected fault never mutates environment state — it looks like a transient
'503' the agent should retry.
"""

from __future__ import annotations

import hashlib

from arh.config import FAULT_RATE

FAULT_MESSAGE = "503 service temporarily unavailable, please retry"


class FaultInjector:
    def __init__(self, episode_seed: int, rate: float = FAULT_RATE):
        self.episode_seed = episode_seed
        self.rate = rate

    def should_fail(self, step_index: int) -> bool:
        digest = hashlib.sha256(f"arh-fault:{self.episode_seed}:{step_index}".encode()).digest()
        draw = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return draw < self.rate


class FaultyEnv:
    """Wraps an environment; presents the same call()/snapshot() interface."""

    def __init__(self, env, episode_seed: int, rate: float = FAULT_RATE):
        self.env = env
        self.injector = FaultInjector(episode_seed, rate)
        self.step_index = 0
        self.faults_injected = 0

    def call(self, tool: str, args: dict) -> dict:
        step = self.step_index
        self.step_index += 1
        if self.injector.should_fail(step):
            self.faults_injected += 1
            return {"ok": False, "error": FAULT_MESSAGE}
        return self.env.call(tool, args)

    def snapshot(self) -> dict:
        return self.env.snapshot()

    def checkpoint(self) -> dict:
        return self.env.checkpoint()

    def restore(self, checkpoint: dict) -> None:
        """Roll back the wrapped environment, but never the fault schedule.

        `step_index` keeps advancing across a rollback on purpose. Rewinding it
        would replay the identical fault draw on every retry, so a step that
        tripped an injected 503 could never succeed — the intervention would
        loop until its retries were spent and the R_fault arm would measure the
        injector, not the agent.
        """
        self.env.restore(checkpoint)
