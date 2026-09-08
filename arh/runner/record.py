"""EpisodeRecord — the unit of evidence every metric is recomputed from.

Every field exists because a formula in CLAUDE.md consumes it; the comment on
each names its consumer. Adding a field is cheap, discovering a missing one
after a paid campaign is not, so the schema is derived backwards from the
metric definitions rather than from what the agent loop happens to produce.

Records are append-only JSONL under results/raw/. `arh metrics --from
results/raw/` must be able to recompute results/metrics.json from these alone —
nothing may live only in memory or only in LangSmith.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

FailureMode = Literal[
    "checker_failed",       # ran to completion, final state wrong
    "timeout",              # node/run wall clock exceeded
    "step_limit",           # hit max_steps = MAX_STEP_FACTOR * bucket
    "no_tool_calls",        # gave a final answer without acting
    "verifier_exhausted",   # Phase 5: retries spent on one step
    "provider_error",       # API failure not attributable to the agent
]


def args_hash(args: dict) -> str:
    """Stable short digest of tool arguments.

    Trajectory comparisons need to know whether two runs called a tool the same
    way without carrying full argument payloads into every record.
    """
    canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def git_sha() -> str:
    """Short SHA of the working tree, for LangSmith project naming and provenance."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


class StepRecord(BaseModel):
    """One agent action. The ordered list of these is the trajectory."""

    index: int
    tool: str | None                    # C_traj_d action-frequency, C_traj_s sequence
    args_hash: str | None               # trajectory identity, without payloads
    ok: bool                            # -> error_count -> C_res
    executed: bool = True               # False when the loop ended before the call ran:
                                        # its tokens are still billed, so they must be
                                        # recorded, but it is not an action or an error
    error: str | None = None
    fault_injected: bool = False        # R_fault: distinguishes injected 503 from real error
    model_call: bool = True             # False for the 2nd+ tool call of one turn.
                                        # A turn can request several tools at once
                                        # (Gemini does unless constrained), and each
                                        # gets its own record so the trajectory is
                                        # complete — but the turn was billed once, so
                                        # only the first carries tokens/latency and
                                        # only these count toward api_calls.
    latency_s: float = 0.0              # -> wall_time_s -> C_res
    input_tokens: int = 0               # -> cost_usd -> C_res, budget guard
    output_tokens: int = 0
    reasoning_tokens: int = 0           # Gemini bills thinking; part of output cost


class EpisodeRecord(BaseModel):
    """One (task, seed, condition, k) run."""

    # --- identity -------------------------------------------------------
    episode_id: str
    task_id: str                        # pass^k groups outcomes by task
    domain: str
    bucket: int                         # s(B) horizon decay, p-hat fit, H50
    variant: int
    seed: int
    k_index: int                        # which of the K repeats

    # --- condition (what distinguishes this run from its siblings) -------
    temperature: float                  # T0 vs T7 split
    # `goal` is the spec-regime arm, not a robustness perturbation: it rides this
    # field because it selects the instruction the same way `prompt` does, but it
    # is excluded from R_Rob (see metrics/robustness.PERTURBATIONS).
    perturbation: Literal["none", "prompt", "fault", "struct", "goal"] = "none"
    wording_index: int = 0              # which committed paraphrase (R_prompt)
    intervention: bool = False          # Phase 5 before/after
    provider: str = ""
    agent_model: str = ""
    thinking_level: str = ""            # experimental knob; changes agent strength

    # --- outcome --------------------------------------------------------
    success: bool                       # y_{t,k}: pass^k, C_out, P_brier, P_cal, P_auroc
    confidence: float | None = None     # c_i in [0,1]: P_brier, P_cal, P_auroc, C_conf
    failure_mode: FailureMode | None = None   # MAST-style labelling of failed episodes
    checker_failures: list[str] = Field(default_factory=list)
    error_detail: str | None = None           # provider/transport exception, verbatim —
                                              # a failure the harness caused must never be
                                              # silently counted as agent unreliability

    # --- resources (C_res takes CV across runs of each of these) ---------
    n_actions: int = 0
    api_calls: int = 0
    error_count: int = 0
    wall_time_s: float = 0.0
    cost_usd: float | None = None       # None when the model has no verified price
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    # --- intervention accounting (Phase 5; all zero in the control arm) ---
    # The intervention buys reliability with extra actions and tokens, so its
    # overhead has to be measurable per episode or the before/after table can
    # report a pass^k gain without its price.
    # Which intervention mechanism produced this episode. Defaults to the
    # pre-registered one so the 22 episodes recorded before this field existed load
    # unchanged and land in the right arm without a migration.
    #   "pruned"    — EXPERIMENT.md as registered: failed turn pruned, hint names
    #                 only the expected arguments.
    #   "localized" — declared post-hoc: same pruning, hint also quotes back the
    #                 arguments the agent passed. See intervention/rollback.py.
    intervention_variant: str = "pruned"
    n_rollbacks: int = 0
    n_verifier_checks: int = 0
    n_verifier_model_calls: int = 0      # VERIFIER_MODEL calls: separately billed
    n_verified_steps: int = 0
    # *Why* the intervention rejected each step, and where it gave up. Counts alone
    # make a `verifier_exhausted` episode uninterpretable: the first 16 recorded
    # (every pipeline task, 0/16) showed n_rollbacks=2 and nothing about the cause,
    # and diagnosing them meant reading `steps` by hand. An arm costing ~1800 calls
    # must not produce failures whose reason was computed and then dropped —
    # `RollbackPolicy.stats` had both of these all along and neither was persisted.
    rollback_reasons: list[str] = Field(default_factory=list)
    exhausted_at_step: int | None = None

    # --- trajectory -----------------------------------------------------
    steps: list[StepRecord] = Field(default_factory=list)
    tool_sequence: list[str] = Field(default_factory=list)  # denormalised for C_traj_*

    # --- traceability ---------------------------------------------------
    langsmith_project: str | None = None
    langsmith_run_id: str | None = None
    git_sha: str = Field(default_factory=git_sha)
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def from_steps(cls, steps: list[StepRecord], **kwargs: Any) -> EpisodeRecord:
        """Build a record, deriving every aggregate from the step list.

        Aggregates are computed here rather than accumulated by the caller so
        that they cannot drift from the trajectory they summarise.
        """
        acted = [s for s in steps if s.tool is not None and s.executed]
        return cls(
            steps=steps,
            tool_sequence=[s.tool for s in acted if s.tool],
            n_actions=len(acted),
            # Model calls, executed or not — all billed. Counted via `model_call`
            # rather than len(steps): a turn requesting two tools produces two
            # records but was one API call, and len(steps) would overstate spend
            # and mislead the quota projection.
            api_calls=sum(1 for s in steps if s.model_call),
            error_count=sum(1 for s in steps if not s.ok and s.executed),
            input_tokens=sum(s.input_tokens for s in steps),
            output_tokens=sum(s.output_tokens for s in steps),
            reasoning_tokens=sum(s.reasoning_tokens for s in steps),
            **kwargs,
        )


class EpisodeWriter:
    """Append-only JSONL sink. One file per campaign shard, resumable.

    Resumability matters: a campaign that dies at episode 400 of 576 must not
    re-spend the budget already spent.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: EpisodeRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    def completed_ids(self) -> set[str]:
        """episode_ids already on disk, so a resumed run can skip them."""
        if not self.path.exists():
            return set()
        ids = set()
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    ids.add(json.loads(line)["episode_id"])
        return ids


def read_records(source: Path, *, dedupe: bool = True) -> list[EpisodeRecord]:
    """Load every record under a file or directory — the input to `arh metrics`.

    Deduplicates on `episode_id`, keeping the last write. The JSONL is
    append-only and two concurrent campaign processes each snapshot the
    completed set at start, so the same episode can legitimately appear twice.
    A duplicate would be counted twice by pass^k and by every consistency
    metric, silently biasing results toward whichever episode was re-run.
    """
    files = sorted(source.glob("*.jsonl")) if source.is_dir() else [source]
    records = []
    for path in files:
        with path.open(encoding="utf-8") as fh:
            records += [EpisodeRecord.model_validate_json(line) for line in fh if line.strip()]
    if not dedupe:
        return records
    by_id = {r.episode_id: r for r in records}      # later writes win
    return list(by_id.values())
