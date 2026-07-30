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
`|iv` (and `|ivloc` for the post-hoc arm added in 5b), so the arms cannot collide
and any of them can resume after a quota stop.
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

## 5b. Declared deviation, added 2026-07-30 AFTER first read-out

**This section was written after seeing data. Everything above it was not.** The
distinction is the whole point of the file, so the added arm is reported *beside*
the pre-registered one and never in place of it.

**What the first data showed.** 22 intervention episodes ran. Every `pipeline`
task failed — **0/16**, all `verifier_exhausted` — while the same tasks pass in
the control arm and `files` passed 6/6 under the intervention. The cause was
measured, not inferred: comparing `args_hash` across the three failed calls in
each episode, **16/16 retried a byte-identical failing call**, at T=0.7. Sixteen
independent stochastic episodes reproducing one action three times is not
variance. The agent had no new information.

It had none because step (3) prunes the failed attempt, and that pruned
`AIMessage` is the only record of *what arguments the agent passed*. The hint
names the tool, the error and the expected arguments — never the supplied ones.
So the agent is told to "retry differently" against a diff it cannot see.

**Why this is a defensible design correction and not tuning-to-win.** The
pre-registration cited 2509.09677 for pruning. That result is about *reasoning*
errors: a model re-reading its own wrong chain entrenches it. A **schema** error
is the inverse — the failed attempt is the one thing identifying the fix. The
registration applied the mechanism outside the regime its citation supports, and
the 0/16 is the consequence. Quoting the arguments back is error localization in
the sense of Tyen et al. (2311.08516): external, factual, about the *action*
rather than the reasoning.

**The added arm changes exactly one thing.** `intervention_loc`
(`intervention_variant="localized"`) uses `LOCALIZED_RETRY_HINT`, which appends
the arguments the agent passed. Pruning still happens, in both arms — a test pins
that, because if the post-hoc arm also stopped pruning it would be a different
experiment and the self-conditioning control would be gone. Same tasks, seeds, K,
temperatures, verifier, and retry cap.

**Reporting rules for this arm, fixed now rather than after seeing its numbers:**

- `metrics.json` keeps `intervention` as the **pre-registered** comparison and adds
  `intervention_by_variant`; each carries `variant` and `preregistered` so a table
  lifted out of context cannot be mistaken for the other arm.
- `compare_arms` filters by variant. Pooling them would blend a 0/16 arm with the
  arm built to fix it and report a middling effect belonging to neither.
- Episode ids: pre-registered stays `|iv` (22 episodes already on disk), post-hoc
  is `|ivloc`.
- **If the post-hoc arm also fails, that is reported too.** It is one declared
  correction, not licence to iterate until something wins.

## 6. Results

**Partially run — see 5b for the first read-out and the deviation it prompted.**
Numbers below stay blank until both arms are complete.

As of 2026-07-30: control 46/48, pre-registered intervention 22/48, post-hoc
`intervention_loc` 0/48. No headline numbers are written here until the arms are
complete, and `results/experiment.json` will be the source for every figure quoted.

The mechanism is nonetheless verified end to end without a provider, on the
scripted replay agent (`tests/test_intervention.py`, 38 tests): under injected
faults the rollback path fires and the episode recovers; a permanently broken step
exhausts its retries and is labelled `verifier_exhausted`; a correct trajectory is
never interrupted. That is evidence the harness works. **It is not evidence about
the agent, and is not a result.**
