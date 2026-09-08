"""LangSmith tracing: project naming, run tags, and run-id capture.

Purpose, from CLAUDE.md: `metrics.json` must carry the LangSmith project names so
every reported number is traceable back to the raw traces that produced it.

Two rules this module enforces.

**Tracing is opt-in and inert without credentials.** Everything here degrades to a
no-op when `LANGSMITH_TRACING` is off or `LANGSMITH_API_KEY` is unset, because the
campaign has to keep running on a machine with no LangSmith access — which is the
machine it currently runs on.

**A project name is recorded only when tracing is configured.** The name is a pure
function of (config, condition, git sha), so it would be trivial to stamp on every
record whether or not tracing was on. That would be a fabricated traceability
claim: a reader following `langsmith_project` to a project that does not exist is
worse off than one seeing `null`. `episode.py` therefore fills the field only when
`enabled()` is true.

Note the precise limit of that guarantee: **configured is not delivered.** The
LangSmith client batches uploads on a background thread and swallows transport and
auth errors, by design — a run with an invalid or revoked key still completes
normally and still records a project name, because nothing local can tell the
difference. Verified: an episode run with a deliberately fake key succeeded, and
recorded both a project and a run id. So `langsmith_project` means "this episode
was configured to trace into that project", not "those traces exist". Confirm the
projects are actually populated before the write-up cites them as evidence.

**The enabled path has not round-tripped against the live service** — no real
`LANGSMITH_API_KEY` is available here. Naming, tagging, run-id capture and every
disabled path are unit-tested; delivery is not.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

TRUTHY = {"1", "true", "yes", "on"}


def enabled() -> bool:
    """True when traces will actually reach LangSmith.

    Both halves matter: `LANGSMITH_TRACING=true` with no key silently drops every
    trace, and a key with tracing off sends nothing. Recording a project name in
    either case would point a reader at something that does not exist.
    """
    tracing = os.environ.get("LANGSMITH_TRACING", "").strip().lower() in TRUTHY
    return tracing and bool(os.environ.get("LANGSMITH_API_KEY", "").strip())


def condition_slug(temperature: float, perturbation: str, intervention: bool) -> str:
    """The arm identifier used in project names: e.g. `t07-none-iv`.

    The decimal point is stripped from the temperature because it reads badly in a
    project name and LangSmith groups on exact strings.
    """
    temp = f"t{temperature:g}".replace(".", "")
    return f"{temp}-{perturbation}-{'iv' if intervention else 'base'}"


def project_name(config: str, temperature: float, perturbation: str,
                 intervention: bool, git_sha: str) -> str:
    """`arh-{config}-{condition}-{git_short_sha}`, per CLAUDE.md.

    The sha is part of the name on purpose: a code change can alter what an
    episode even means, so traces from different commits must not pool into one
    project where they would be silently compared.
    """
    return f"arh-{config}-{condition_slug(temperature, perturbation, intervention)}-{git_sha}"


def run_tags(*, task_id: str, bucket: int, seed: int, k_index: int,
             perturbation: str, intervention: bool) -> list[str]:
    """Tags for filtering runs in the LangSmith UI (the set CLAUDE.md names)."""
    return [
        f"task:{task_id}",
        f"bucket:{bucket}",
        f"seed:{seed}",
        f"k:{k_index}",
        f"perturbation:{perturbation}",
        f"intervention:{str(intervention).lower()}",
    ]


@dataclass
class TraceHandle:
    """What an episode learned about its own trace."""

    project: str | None = None
    run_id: str | None = None
    enabled: bool = False
    tags: list[str] = field(default_factory=list)


@contextmanager
def trace_episode(
    *,
    config: str,
    temperature: float,
    perturbation: str,
    intervention: bool,
    # Tagged separately from `intervention` so the pre-registered and post-hoc arms
    # are filterable in LangSmith; every number must stay traceable to its arm.
    intervention_variant: str = "pruned",
    git_sha: str,
    task_id: str,
    bucket: int,
    seed: int,
    k_index: int,
    metadata: dict | None = None,
) -> Iterator[TraceHandle]:
    """Route one episode's runs into its project, capturing the root run id.

    Yields a `TraceHandle` that is populated on exit. When tracing is disabled the
    handle stays empty and no LangSmith import happens at all, so the runner has
    no hard dependency on the service being reachable.
    """
    handle = TraceHandle(enabled=enabled())
    if not handle.enabled:
        yield handle
        return

    from langchain_core.tracers.context import collect_runs
    from langsmith.run_helpers import tracing_context

    handle.project = project_name(config, temperature, perturbation, intervention, git_sha)
    handle.tags = run_tags(task_id=task_id, bucket=bucket, seed=seed, k_index=k_index,
                           perturbation=perturbation, intervention=intervention)
    if intervention:
        # Only on treated runs: an `iv:pruned` tag on every control run would be
        # noise, and the control has no variant.
        handle.tags = [*handle.tags, f"iv:{intervention_variant}"]
    try:
        with collect_runs() as collected, tracing_context(
            project_name=handle.project,
            tags=handle.tags,
            metadata={"task_id": task_id, "bucket": bucket, "seed": seed,
                      "k_index": k_index, "perturbation": perturbation,
                      "intervention": intervention,
                      "intervention_variant": intervention_variant if intervention else None,
                      **(metadata or {})},
        ):
            yield handle
    finally:
        # A tracing failure must never take an episode down with it: the episode's
        # outcome is decided by the checker, and losing a trace link is a
        # traceability gap, not an agent failure.
        try:
            runs = getattr(collected, "traced_runs", None) or []
            if runs:
                handle.run_id = str(runs[0].id)
        except Exception:
            handle.run_id = None
