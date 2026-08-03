# EXPERIMENT_SPEC_REGIME.md — does the collapse need an underspecified task?

**Status: pre-registered.** Written and committed while the `goal` arm was still
collecting its first episodes, before any goal-arm number had been read. The
campaign was launched minutes earlier (48 episodes, ~1,792 calls); at the time of
writing `results/raw/episodes.jsonl` contained 0 goal episodes. Everything below
is a prediction. The numbers go into the Results section unedited, including if
they refute the hypothesis.

Companion to `EXPERIMENT.md` (the intervention). Different question, same rules.

---

## 0. Why this arm exists

The baseline campaign completed at 48/48 with **no horizon decay at all**:

```
pass^1 = pass^4 = 1.000      s(B) = 1.000 for B = 5, 10, 20, 40
p̂ = 1.0                      H50 = null        variance_by_bucket = 0.0
```

That is not a measurement of a reliable agent so much as a measurement of an
easy specification. The cause is visible in the instructions: all four wordings
name **every tool call, every intermediate table and every parameter**. A
bucket-40 task is 40 clauses each naming one call, so each step is a
transcription rather than a decision, and per-step success is ~1.0 by
construction. `p^n` cannot compound when `p = 1`.

The `prompt` arm cannot expose this, because a paraphrase rewords the recipe
without removing it — every paraphrase still names `g1a…g1d` (pinned by
`test_intermediate_table_names_are_withheld`). Hence a spec regime rather than
another perturbation.

**The `goal` arm withholds the decomposition and nothing else.** Same tasks, same
seeds, same tools, same checkers, same K, same temperature. Each goal states the
end state it must reach; the agent chooses the tool sequence and invents and
tracks its own intermediate names. Every procedural word (`load`, `filter`,
`aggregate`, `sort`, `group` / `create`, `search`, `write`, `append`, `copy` /
`look up`, `create`, `add`, `apply`, `submit`) drops to **zero occurrences**,
pinned by `test_the_procedure_is_withheld_not_merely_reworded`.

## 1. Hypothesis (ex ante)

> Withholding the step-by-step decomposition introduces genuine per-step
> uncertainty, so the goal-only regime shows a measurable `pass^k` collapse and
> a `p̂ < 1` that the enumerated regime cannot produce — and the collapse grows
> with horizon, because a self-chosen intermediate must be tracked across every
> later goal that consumes it.

Directional predictions, so the result can be wrong:

| Quantity | Prediction | Why |
|---|---|---|
| `pass^1` | **down**, 10–40 pts | Planning is a new failure surface the enumerated regime does not have |
| `pass^4` | down **more than `pass^1`** | Independent plan choices per run; `pass^k` punishes exactly that variance |
| `p̂` | **< 1.0**, giving a finite `H50` | The headline the enumerated arm cannot produce |
| `s(B)` | **monotonically decreasing** in B | Segments 2+ consume the previous goal's output, so one bad intermediate poisons the rest |
| worst bucket | **b40** | 8 chained goals, 8 self-chosen naming schemes to keep straight |
| `C_out` | **< 1.0** | Runs will disagree about the decomposition |
| dominant failure | `checker_failed`, not `step_limit` | A wrong-but-complete plan should produce wrong state, not thrashing |
| `n_actions` | **up** vs enumerated | Exploration and re-reading of intermediate tables |

**Pre-specified null result.** If `pass^1` and `pass^4` both stay ≥ 0.95 and `p̂`
stays at 1.0, the arm has **failed to induce a collapse** and is reported that
way. The conclusion then is that this suite is too easy for this agent to show
horizon decay under any specification the harness can express — a legitimate
negative finding about the *suite*, and the honest headline becomes "no collapse
measurable at B ≤ 40 on 12 mock-tool tasks" rather than a collapse number.

**Pre-specified invalid result.** If failures are dominated by `step_limit` at
low buckets, or if the same task fails in every run for the same structural
reason, the goal instruction is **ambiguous rather than harder** and the arm is
void — a task the agent cannot satisfy is a broken task, not a measured
collapse. Diagnostic: read the trajectories. A planning failure picks a wrong
sequence; an ambiguity failure picks a right sequence and disagrees about a
name or a column. If the arm is void it gets fixed and re-collected, and the
void episodes are discarded, not reported.

## 2. Controls — what stops this from being a rigged collapse

1. **Ground truth is untouched.** Same `Checker`, same `solution`, same seeds. The
   canonical trace still passes under the goal instruction —
   `test_canonical_trace_still_satisfies_the_checker`, one task per domain at
   B=5 and B=40. A truncated trace still fails, so satisfiability was not bought
   by loosening anything.
2. **The agent is not weakened.** Same model, same `thinking_level=low`, same
   temperature, same `max_steps = 2.5 × bucket`, same tool whitelist. Only the
   prompt's level of guidance differs.
3. **Everything the checker pins is retained.** The goal instruction still names
   the `reportK` tables, the exact file contents and the line-item order —
   `test_checker_pinned_targets_are_retained`. Withholding guidance must not
   become withholding requirements.
4. **Excluded from `R_Rob`.** Folding it in would conflate "brittle to rewording"
   with "cannot plan", and would retroactively move an already-published
   `R_Rob = 0.969`. Pinned by `test_goal_episodes_leave_R_Rob_untouched`.
5. **Excluded from the headline profile.** The reported `pass_k` / `horizon` /
   dimension scores continue to describe the enumerated agent, so this arm cannot
   silently restate the study's main numbers —
   `test_goal_episodes_stay_out_of_the_headline`.
6. **Paired comparison.** Only (task, k, temperature) cells both regimes actually
   ran are compared, so a half-finished arm cannot look like a collapse by
   covering different tasks — `test_spec_regimes_pairs_on_shared_cells_only`.
7. **No tuning to taste.** The goal wordings are frozen as committed. If the arm
   produces a collapse, the wordings are not revisited to make it larger; if it
   produces a null, they are not revisited to make it appear.

## 3. Stated limitation, before seeing the data

A collapse here would be evidence that **this agent cannot plan a 40-step
decomposition reliably**, which is a weaker and different claim than "long
horizons compound per-step error". Both regimes have the same 40 required steps,
so a difference between them is attributable to planning load, not to horizon
length alone. The horizon claim rests on the *shape* of `s(B)` within the
goal-only regime — if `s(B)` falls with B there, compounding is doing real work;
if it is flat but low, the cost is a fixed planning tax and the `p^n` framing
does not apply.

Also: 12 tasks, one model family, mock tools, K=4. A `pass^4` estimated from 4
runs per task has wide error bars, and this arm cannot distinguish "wrong plan"
from "right plan, poorly executed" without trajectory labelling that is not
built.

## 4. Protocol

- `uv run arh campaign --config smoke --arms goal --yes` — 48 episodes
  (12 tasks × K=4), T=0.7, no intervention, JSON observations.
- Recorded to the same `results/raw/episodes.jsonl` with `perturbation="goal"`;
  resumable and idempotent by `episode_id` like every other arm.
- Read out with `uv run arh metrics` → `spec_regimes` in `metrics.json`, rendered
  by `arh report` as "Task specification: enumerated vs goal-only".
- ~1,792 model calls, ~$1.01 notional (total ~$6.07 against the $10 cap).

## 5. Results

_Not yet read out. The arm was collecting when this file was committed._
