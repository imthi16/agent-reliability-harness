# EXPERIMENT.md — checkpoint + verifier-gated rollback

**Status: pre-registered. Written and committed before any intervention episode was
executed against a live model** (2026-07-29, commit that adds `arh/intervention/**`).
The intervention arm cannot run today — the Gemini free-tier daily quota is
already spent on the baseline campaign, which is itself only 14/48 episodes
complete. Everything below is therefore a prediction, not a description. When the
numbers arrive they go in the Results section unedited, including if they refute
the hypothesis. No tuning before the first read-out.

---

## 1. Hypothesis (ex ante)

> Checkpointing verified steps and rolling back on verifier failure — with the
> failed attempt pruned from context and an externally-localized error injected —
> raises `pass^K` and `H50` relative to an identical agent with the intervention
> off, without materially reducing `pass^1` or costing more than ~2× the tokens.

Directional predictions, so the result can actually be wrong:

| Quantity | Prediction | Why |
|---|---|---|
| `pass^K` | **increases**, and by more than `pass^1` | Rollback removes variance-driven single-run losses, which is what `pass^K` punishes |
| `pass^1` | flat to slightly up; **not** down by more than ~2 pts | The intervention only fires after a step the agent itself would have had to recover from |
| `p̂`, `H50` | **increase** | Per-step survival is exactly what step-level verification protects |
| token cost | **1.3×–2.0×** | Retries are capped at 2/step, and the default verifier is deterministic (0 extra model calls) |
| `error_count` | **decreases** | Failed calls are the trigger, so they get repaired instead of accumulating |
| `failure_mode` mix | `checker_failed` shifts toward `verifier_exhausted` | Errors that used to poison downstream state now stop the episode explicitly |
| bucket-40 tasks | largest absolute gain | Compounding is worst where the horizon is longest |

**Pre-specified null result.** If `Δpass^K ≤ 0`, or the cost multiple exceeds 2.5×
for a gain under 5 pts, the intervention is reported as **not working**, with the
failure-mode table as the explanation. That is a publishable outcome here — the
literature is genuinely split (Reflexion 2303.11366 vs. Huang et al. 2310.01798),
and a null on a mock-tool suite is evidence.

## 2. Mechanism, and the paper each part comes from

Per verified step: **verify → checkpoint**, and on failure **restore → prune →
localize → retry** (max 2, then `verifier_exhausted`).

1. **Deterministic verification first** (`intervention/verifier.py`). `tool_error`
   (the call returned `ok: false`) and `no_progress` (a state-mutating call
   succeeded but left the environment byte-identical). Read-only tools are exempt
   from the second. Judgment-based checks go to `VERIFIER_MODEL` behind a yes/no
   rubric, **off by default** — quota, and CLAUDE.md restricts model judgment to
   steps that genuinely need it.
2. **Environment checkpoint on pass** (`intervention/checkpointer.py`), SQLite,
   one thread per episode.
3. **Environment restore on fail.** Without this the retry builds on corrupt
   state and cannot succeed.
4. **Prune the failed attempt** — whole `AIMessage`/`ToolMessage` pair.
   *2509.09677*: a model conditioned on its own past error keeps making it. The
   Gemini 3.x `thoughtSignature` rule forces the same granularity independently.
5. **Inject one external localization line.** *2311.08516*: models can correct
   errors they cannot find, so the finding must come from outside.
   *2310.01798*: free-form self-critique does not work, which is why there is no
   "think about what went wrong" turn anywhere in this design.
6. **Bounded retries** — 2 per step, then the episode fails with a distinct label
   rather than looping.

## 3. Controls — what stops this from being a rigged win

**The verifier holds no ground truth.** It is constructed from the domain and the
instruction *the agent was given* — never a `Task`, so never `task.solution`,
`task.checker`, or `task.min_steps`. A verifier holding the canonical trace could
reject every deviation and walk the agent down the correct path; the resulting
`pass^k` gain would measure the oracle, and nothing in the output would reveal it.

Two tests pin this behaviourally rather than by assertion:

- `test_canonical_trajectory_triggers_no_rollback` — a correct trajectory
  completes with **0 rollbacks** on all three domains. No false positives.
- `test_intervention_cannot_rescue_an_agent_that_stops_early` — an agent that
  drops its last action **still fails**, with 0 rollbacks. The verifier cannot
  know the task needed one more step, and it does not pretend to.

**Both arms run the same graph.** `build_agent(intervention=None)` is the control;
the agent node and tool node are literally the same code objects. Separate graphs
would let a later edit to one confound the comparison.

**Same step budget for both arms.** `max_steps = 2.5 × bucket` either way, so
retries are spent out of the same action allowance. This is deliberate and it can
hurt the intervention — the pilot agent already used ~2× the canonical actions, so
retries may push episodes into `step_limit`. A larger budget for the treated arm
would confound "verification helps" with "more attempts help".

**Paired comparison.** `compare_arms` counts only
`(task, k_index, temperature, perturbation)` cells present in **both** arms, and
reports how many episodes it excluded. A part-finished intervention arm covering
only the short buckets would otherwise beat a complete control arm on horizon
alone.

**Same seeds.** `episode_seed` is a pure function of the task, so both arms face
byte-identical environments.

## 4. Stated limitation, before seeing the data

**The intervention cannot detect premature completion.** It gates *executed
steps*; an agent that stops early emits a final answer, which routes straight to
`END` without a tool call to verify. Every non-oracular completion gate needs
model judgment (or instruction parsing fragile across four paraphrase wordings),
so v1 does not have one.

This bounds the hypothesis: the effect should concentrate on episodes failing via
tool errors and corrupted intermediates, and should be ~0 on episodes that fail by
stopping early. The failure-mode table is the diagnostic — if the control arm's
failures are mostly `checker_failed` from short trajectories, expect a small
effect, and that would not be a defect in the mechanism.

Also: 12 smoke tasks, mock tools, one model family (`gemini-3.1-flash-lite`),
`THINKING_LEVEL=low`. Nothing here generalizes past that without saying so.

## 5. Protocol

```bash
uv run arh run --config smoke --yes            # control arm (48 episodes) — must finish first
uv run arh experiment --config smoke --yes     # intervention arm, same tasks/seeds/K
uv run arh experiment --compare-only           # recompute the table, spends nothing
```

Both arms write to `results/raw/episodes.jsonl`; `episode_id` ends `|base` or
`|iv`, so the arms cannot collide and either can resume after a quota stop.
`results/experiment.json` holds the full paired comparison.

Deviations from CLAUDE.md's Phase-5 sketch, both deliberate:

- **Env checkpoints, not LangGraph `SqliteSaver`.** LangGraph checkpoints the
  message list; what a bad step corrupts is the environment, which LangGraph never
  sees. A `SqliteSaver` would restore the conversation and leave the corruption in
  place — and restoring messages would bring the failed attempt *back*, which is
  the opposite of (4) above. Same SQLite dependency, correct target.
- **Verifier rubric off by default.** One extra model call per step is not
  affordable on the free tier, and the deterministic checks cover the dominant
  failure signal (the pilot episodes averaged 5–9 failed tool calls each).

## 6. Results

**Not yet run.** Blocked on free-tier quota; the control arm is 14/48 complete.
No numbers will be written here until both arms have real episodes on disk, and
`results/experiment.json` will be the source for every figure quoted.

The mechanism is nonetheless verified end to end without a provider, on the
scripted replay agent (`tests/test_intervention.py`, 38 tests): under injected
faults the rollback path fires and the episode recovers; a permanently broken step
exhausts its retries and is labelled `verifier_exhausted`; a correct trajectory is
never interrupted. That is evidence the harness works. **It is not evidence about
the agent, and is not a result.**
