# Agent Reliability Harness

**Accuracy is not reliability.** An agent that solves a task 90% of the time on
one attempt is not a 90%-reliable agent: ask it to succeed on eight independent
attempts and, if the runs were independent, you get 43%. Long horizons compound
the same way — a 40-step task needs 40 consecutive correct decisions, so a
per-step success rate of 0.98 yields `0.98^40 ≈ 45%` end-to-end. Benchmarks that
report `pass@1` measure the best case of a distribution and say nothing about its
spread, which is exactly what matters when an agent runs unattended. This repo
independently reimplements the Princeton HAL agent-reliability metric profile
([arXiv:2602.16666](https://arxiv.org/abs/2602.16666)) on a custom LangGraph
agent to measure **whether** that compounding actually shows up — and to tell a
real horizon collapse apart from a `pass^k` drop that only looks like one.

On this suite it did not show up. The interesting result is what happened next:
the harness produced a `pass^k` drop that looked exactly like a horizon collapse,
and its own horizon fit refuted it.

> **Status: campaign closed.** 288 episodes across six arms, 48/48 each —
> baseline, two intervention variants, paraphrase, fault injection, and a
> goal-only specification regime. Collected over six weeks of unattended sittings
> against a 500 requests/day/model free-tier ceiling
> (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, read off a live 429), for
> $6.17 notional of a $10 cap. `arh campaign --dry-run` reports 0 pending; the
> one uncollected arm is the `R_struct` stretch, left out on purpose. **Every
> number below is generated from `results/metrics.json` by `arh report` — never
> typed.** Slots that were not measured read `null`, not `0`.

## What the study found

**The agent did not collapse, and two deliberate attempts to make it collapse
failed.** The baseline is unanimous — `pass^1 = pass^4 = 1.000`, `s(B)` flat from
B=5 to B=40, `p̂ = 1.000`, so `H50` is undefined and reported as `null`.
Paraphrasing the instructions cost 4 points (`R_prompt = 0.958`); withholding the
step-by-step decomposition entirely cost 2 (accuracy 0.979). At B ≤ 40, with this
task family and this model, there is no horizon-driven collapse to measure.

**Then the goal-only arm produced one — and the harness refuted it.** Its `pass^k`
falls 0.979 → 0.917, and in the `pipeline` domain alone 0.938 → 0.750, a
**18.8-point** drop that reads exactly like compounding. It is not: `p̂ = 0.9998`
and `s(B)` is flat at B = 10, 20 and 40, with the *shortest* bucket the only
imperfect one — the reverse of what `p^n` predicts, where long horizons fail
first. The whole drop is one brittle B=5 cell hitting the step cap.

**An evaluation reporting only `pass^k` would have published those 18.8 points as
a horizon collapse.** Discriminating the two is what a reliability profile is for,
and it is the result this repo actually demonstrates. The absence of decay is the
honest headline; catching the false positive is the finding.

<!-- ARH:BEGIN generated — edits here are overwritten by `arh report` -->

## Headline

- **pass^1 = 1.000** → **pass^4 = 1.000**  (**-0.0 pts**)
- effective per-step success **p̂ = 1.000** → **H50 = null steps**
- overall **R = 0.965**  R_Con = 0.922  R_Pred = 1.000  R_Rob = 0.972
- computed from **48 baseline episodes** (336 total), models: gemini-3.1-flash-lite
- ⚠️ predictability rests on **0 failed** and **48 passed** scored episodes: `P_brier` / `P_cal` / `P_auroc` all measure telling the two apart, so with a minority class this thin they are **unevidenced, not high**.

## Reliability metric profile

| dimension | metric | value | definition |
|---|---|---|---|
| Consistency | `C_out` | 1.000 | outcome agreement across the K repeats |
| Consistency | `C_traj_d` | 0.940 | 1 − mean Jensen–Shannon distance between action-frequency distributions |
| Consistency | `C_traj_s` | 0.899 | 1 − normalised Levenshtein distance between tool sequences |
| Consistency | `C_res` | 0.848 | exp(−mean CV) over cost, wall time, api_calls, n_actions, error_count |
| Consistency | `C_conf` | 1.000 | exp(−CV of confidence) — reported, excluded from R_Con per HAL |
| Predictability | `P_brier` | 1.000 | 1 − mean squared error of self-reported confidence |
| Predictability | `P_cal` | 1.000 | 1 − ECE over 10 equal-width confidence bins |
| Predictability | `P_auroc` | null | confidence ranks a success above a failure (Mann–Whitney U) |
| Robustness | `R_prompt` | 0.958 | accuracy retained under the committed instruction paraphrases |
| Robustness | `R_fault` | 0.979 | accuracy retained under 15% transient tool faults |
| Robustness | `R_struct` | 0.979 | accuracy retained with observations rendered as YAML (stretch) |
| **Consistency** | **`R_Con`** | **0.922** | `(C_out + (C_traj_d + C_traj_s)/2 + C_res) / 3` |
| **Predictability** | **`R_Pred`** | **1.000** | `P_brier` |
| **Robustness** | **`R_Rob`** | **0.972** | `mean(R_prompt, R_fault [, R_struct])` |
| **Overall** | **`R`** | **0.965** | `(R_Con + R_Pred + R_Rob) / 3` |

## pass^k curve

| k | B=5 | B=10 | B=20 | B=40 | all tasks |
|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |
| 2 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |
| 3 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |
| 4 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |

## Horizon decay

| B (steps) | observed s(B) | i.i.d. p̂^B | var(p̂_t) | note |
|---|---|---|---|---|
| 5 | 1.000 | 1.000 | 0.000 |  |
| 10 | 1.000 | 1.000 | 0.000 |  |
| 20 | 1.000 | 1.000 | 0.000 |  |
| 40 | 1.000 | 1.000 | 0.000 |  |

## Task specification: enumerated vs goal-only

| metric | enumerated | goal-only | delta |
|---|---|---|---|
| pass^1 | 1.000 | 0.979 | -2.1 pts |
| pass^4 | 1.000 | 0.917 | -8.3 pts |
| accuracy | 1.000 | 0.979 | -2.1 pts |
| p̂ (per-step success) | 1.000 | 1.000 | -0.000 |
| H50 (steps) | null | 3385.6 |  |
| R_Con | 0.922 | 0.876 |  |
Paired on 48 (task, k, temperature) cells. Same tasks, same seeds, same checkers — only the instruction's level of guidance differs. The enumerated instruction names every tool call and intermediate table; the goal-only instruction states each goal's end state and withholds the decomposition.

Not included in `R_Rob`: this is a specification regime, not a perturbation.

Failure modes — enumerated: `{}`; goal-only: `{"step_limit": 1}`

## Intervention: checkpoint + verifier-gated rollback

| metric | control | intervention | delta |
|---|---|---|---|
| pass^1 | 1.000 | 0.708 | -29.2 pts |
| pass^4 | 1.000 | 0.667 | -33.3 pts |
| accuracy | 1.000 | 0.708 | -29.2 pts |
| p̂ | 1.000 | 0.987 | -0.013 |
| H50 (steps) | null | 52.3 | null |
| R_Con | 0.922 | 0.890 | -0.032 |
| R_Pred | 1.000 | 1.000 | 0.000 |
| mean tokens/episode | 81837 | 51759 | 0.63x |
| mean actions/episode | 22.0 | 17.3 |  |
| rollbacks/episode | 0.000 | 0.875 |  |
| tokens/episode, cells both completed (n=34) |  |  | 0.99x |
Paired on 48 (task, k, temperature, perturbation) cells; unpaired episodes excluded: 192 control-only, 0 intervention-only.

Failure modes — control: `{}`; intervention: `{"verifier_exhausted": 14}`

⚠️ **the treated arm used 0.63x the control's tokens, but also only 17.3 actions per episode against 22.0 — its episodes ended sooner, so this must not be read as the intervention being cheaper; over the 34 cells both arms completed it is 0.99x**

---

_Generated from `results/metrics.json` (git `88f9270`). Regenerate with `uv run arh report`; every number is recomputable from `results/raw/` via `uv run arh metrics`._

<!-- ARH:END -->

## Figures

The finding, in one figure — the same arm on both panels:

![a pass^k drop with no horizon signature](results/plots/false_positive.png)

`pass^k` is the probability that **all** k independent runs of a task succeed
([τ-bench](https://arxiv.org/abs/2406.12045)'s unbiased estimator — not `pass@k`,
which is the probability that *at least one* succeeds). Read the left panel alone
and this is a horizon collapse. The right panel is the same episodes cut by
horizon length, and it says the drop lives in the shortest bucket — so
compounding, which kills long horizons first, is not what is happening.

| | |
|---|---|
| ![pass^k by horizon bucket](results/plots/pass_k_curve.png) | ![success against horizon length](results/plots/horizon_decay.png) |

Both baseline figures are flat at 1.000, and both say so in words: every series
coincides at the ceiling because every task was unanimous across all four runs. A
flat line here is a measurement, not a missing series.

The horizon figure fits `log s(B) = B·log p̂` through the origin and plots the
i.i.d. `p̂^B` curve against the observed `s(B)`. **The quality of that fit is
itself a finding.** [arXiv:2604.11978](https://arxiv.org/abs/2604.11978) argues
long-horizon degradation is systematic rather than independent per-step noise, so
a negative R² is evidence for their claim, not a broken fit — which is why the
figure prints R² next to `p̂` instead of quoting a confident-looking `H50`.

The two specification regimes on one axis, which is what isolates planning load
from horizon length:

![success against horizon, by task specification](results/plots/spec_regime_horizon.png)

![reliability metric profile](results/plots/metric_profile.png)

## Method

**36 tasks: 3 domains × 4 horizon buckets (B ∈ {5, 10, 20, 40} required tool
steps) × 3 variants.** Domains are deterministic in-memory mocks — a
data-pipeline workspace, a simulated filesystem, an order/CRM backend — so every
outcome is checked programmatically and no LLM judges success.

Two design choices carry the experiment:

- **Tasks are generated by executing their own solution.** Each task builds a
  fresh environment, runs its canonical trace step by step, then freezes the
  resulting state snapshot into the checker as exact-equality assertions. The
  ground truth cannot disagree with the tools, because the tools produced it.
- **Long-bucket tasks are compositions of short ones.** A B=40 task chains eight
  five-step segments, each consuming the previous segment's output. One wrong
  intermediate poisons everything downstream — that dependency *is* the
  phenomenon under study, not an accident of task design.

The agent under test is a raw LangGraph `StateGraph` ReAct loop (not
`langgraph.prebuilt`, deprecated in 1.x, which also hides the per-step hook the
trajectory metrics need). The hook records tool name, argument hash, latency and
tokens; after the final answer, one extra turn elicits a 0–100 self-confidence
score, which is what makes the predictability dimension measurable. Two sampling
conditions (T=0.0 and T=0.7) separate stochastic from systematic unreliability.

### Metrics

Implemented to the formulas published at
[hal.cs.princeton.edu/reliability](https://hal.cs.princeton.edu/reliability/),
each unit-tested against hand-computed fixtures rather than snapshots of this
implementation's own output:

| Dimension | Metrics |
|---|---|
| Consistency | `C_out`; `C_traj_d` (Jensen–Shannon distance over action-frequency distributions); `C_traj_s` (normalised Levenshtein over tool sequences); `C_res` (CV over cost, time, calls, actions, errors); `C_conf` |
| Predictability | `P_brier`; `P_cal` (1 − ECE, 10 bins); `P_auroc` (Mann–Whitney U) |
| Robustness | `R_prompt` (committed paraphrases); `R_fault` (15% transient tool faults); `R_struct` (observations as YAML) |

Plus `pass^k` for k = 1..K, per-bucket `s(B)`, the fitted per-step success `p̂`,
and the step half-life `H50 = ln(0.5)/ln(p̂)`.

Two properties of the specified formulas surfaced from testing them, both
recorded in `PROGRESS.md`: **`C_out` is degenerate for binary outcomes** — for
`y ∈ {0,1}` the variance ratio is always `K/(K−1) > 1` whenever `0 < p̂ < 1`, so
after clipping it can only return 1 or 0, making it a unanimity indicator rather
than a graded score — and **`P_brier` cannot go negative**, so 0.8 is barely
better than always guessing, not a good result.

## Intervention

Pre-registered in **[`EXPERIMENT.md`](EXPERIMENT.md)** — hypothesis, directional
predictions, and a pre-specified null result, committed before any intervention
episode ran against a live model.

Per verified step: **verify → checkpoint**; on failure **restore → prune →
localize → retry** (max 2, then the episode fails as `verifier_exhausted`). Each
part is literature-motivated rather than invented:

1. **Deterministic verification first** — the call returned `ok: false`, or a
   state-mutating call succeeded but left the environment byte-identical.
   Judgment-based checks go to a separate verifier model behind a yes/no rubric,
   off by default.
2. **Restore the environment**, not the conversation. Without this the retry
   builds on corrupted state and cannot succeed.
3. **Prune the failed attempt** — whole message pairs.
   [2509.09677](https://arxiv.org/abs/2509.09677): a model conditioned on its own
   past error keeps making it. Gemini 3.x's `thoughtSignature` requirement forces
   the same granularity independently.
4. **Inject one external localization line.**
   [2311.08516](https://arxiv.org/abs/2311.08516): models can correct errors they
   cannot *find*, so the finding must come from outside.
   [2310.01798](https://arxiv.org/abs/2310.01798) is why there is no "think about
   what went wrong" turn anywhere in this design.

**The control that makes the result meaningful: the verifier holds no ground
truth.** It is constructed from the domain and the instruction the agent itself
received — never from a `Task`, so never from the solution trace, the checker, or
the required step count. A verifier holding the canonical trace could reject any
deviation and walk the agent down the correct path, and the resulting `pass^k`
gain would measure the oracle while looking exactly like a real result. Two tests
pin this behaviourally rather than by assertion: a canonical trajectory completes
with **zero rollbacks** on all three domains, and an agent that simply stops one
step early **still fails**.

![checkpoint + verifier-gated rollback, before and after](results/plots/intervention_delta.png)

**It lost.** 29.2 points of `pass^1`, 33.3 of `pass^K`, with 14 episodes ending
`verifier_exhausted`. It also looks 0.63× as expensive in tokens, and that number
is a trap worth reading twice: on the 34 cells **both** arms completed it is
0.99× — the apparent saving is just episodes quitting early. So it is no cheaper
where it does the same work, and it fails a third of the time it previously
succeeded.

The mechanism is sound and so is the literature behind it. The problem is the
baseline: on an agent that never fails there is nothing for a rollback to
recover, and every rollback it does perform is a chance to break a run that was
already correct. `EXPERIMENT.md` pre-registered the hypothesis, the directional
predictions and the null before any episode ran, so this is reported as what it
is rather than tuned until it won.

## Reproduce

```bash
uv sync                                    # Python 3.12 + locked deps
uv run pytest -q                           # full suite; no API key needed
uv run arh metrics && uv run arh report    # recompute every number and figure from results/raw/
```

Verified from a clean clone with no `.env` and no API key. **The raw episodes are
committed** (`results/raw/episodes.jsonl`), so that third command reproduces the
exact numbers above rather than merely exercising the code — the point of the
"every number is recomputable" rule is that someone else can check it. Note it
rewrites `results/metrics.json`, `results/plots/` and the generated README block
in place; to recompute without touching the committed evidence, redirect it:

```bash
uv run arh metrics --from results/raw/ --out /tmp/metrics.json
uv run arh report  --metrics /tmp/metrics.json --out-dir /tmp/arh-report
```

To collect new episodes, put `GOOGLE_API_KEY` in `.env`, then:

```bash
uv run arh campaign --dry-run              # per-arm pending counts + call estimate
uv run arh campaign --config smoke --yes   # one sitting; exit 3 means "resume tomorrow"
```

`scripts/daily_campaign.sh` wraps that for cron. Campaigns are resumable and
re-spend nothing: completed episodes are skipped by `episode_id`, a quota stop
records no partial episode, and a lock file stops two sittings racing the same
JSONL.

## Honest limitations

- **Mock tools, not real APIs.** Deterministic environments are what make
  outcomes exactly checkable and runs reproducible; they are also easier than
  real tools, so absolute scores do not transfer. The *shape* of the decay is the
  claim, not the level.
- **One model family.** `gemini-3.1-flash-lite` at `THINKING_LEVEL=low`, chosen
  for the API access available and its free-tier quota. Provider is one env var
  (`ARH_PROVIDER`) and no model string appears outside `config.py`, but
  cross-family claims are not supported by this data.
- **12 tasks in the `smoke` config**, K=4. The `full` config (36 tasks, K=8, both
  temperatures) is 576 episodes ≈ 21,000 calls and is not reachable on a free
  tier. With 12 tasks × 4 runs, one brittle cell moves `pass^4` by 8 points —
  which is exactly how the 18.8-point drop above arose.
- **T=0.7 only. The T0 condition is designed and unexercised.** Separating
  stochastic from systematic unreliability needs both, and a paired T0 baseline
  arm is affordable (~1,150 calls, ~$1.10 notional). It is not run because it is
  blocked first: `compute_metrics` selects the profile population by perturbation
  and intervention, *not* temperature, so T0 episodes would silently pool with T7
  into one headline `pass^k`. That split has to exist before the arm runs.
- **Predictability is unevidenced, not perfect.** `P_brier = 1.000`,
  `P_cal = 1.000`, `P_auroc = null` rest on **0 failed** and 48 passed baseline
  episodes. All three measure telling successes from failures apart; with no
  minority class there is nothing for them to discriminate, and the metrics report
  the class balance beside the score for exactly this reason.
- **The B=5 bucket is void across every arm.** Its failures are step-cap hits —
  `MAX_STEP_FACTOR = 2.5` allows 12 actions for a 5-step task, and a run that
  planned correctly was cut off one action from the end. Horizon claims are read
  on B ∈ {10, 20, 40}.
- **The goal-only arm does not hold required step count constant.** In the `files`
  domain, whose checkers pin final bytes, a 5-step canonical segment can collapse
  into one write — 0.48× the enumerated arm's actions — so the bucket label
  overstates the work. Its horizon claim is restricted to `pipeline` (1.09–1.50×);
  the pooled figure mixes domains and is labelled as such. Declared post-hoc in
  `EXPERIMENT_SPEC_REGIME.md` §5b.
- **Thinking budget is an experimental variable, not a default.** More reasoning
  makes the agent stronger and would flatten any decay further, so
  `THINKING_LEVEL` is pinned at `low` across all 288 episodes rather than left at
  the library default.
- **The intervention cannot detect premature completion.** It gates executed
  steps; an agent that stops early emits a final answer with no tool call to
  verify. The effect should therefore concentrate on tool-error and
  corrupted-state failures and be ~0 on early stops — stated ex ante in
  `EXPERIMENT.md` §4.
- **`cost_usd` is notional.** Free-tier requests are billed $0, so the recorded
  $6.17 is what the tokens *would* cost at published standard-tier prices
  (verified against ai.google.dev/gemini-api/docs/pricing, 2026-07-29). Token
  counts are always recorded, so cost stays recomputable; the binding real
  constraint was quota, not money.

## Research grounding

| Paper | What this repo takes from it |
|---|---|
| [2602.16666](https://arxiv.org/abs/2602.16666) — Towards a Science of AI Agent Reliability | the 12-metric / 4-dimension profile and its exact formulas |
| [2603.29231](https://arxiv.org/abs/2603.29231) — Beyond pass@1 | duration-bucket design, reliability decay curve, variance vs horizon |
| [2604.11978](https://arxiv.org/abs/2604.11978) — The Long-Horizon Task Mirage | degradation is systematic and non-additive, not noise |
| [2406.12045](https://arxiv.org/abs/2406.12045) — τ-bench | the `pass^k` estimator and the accuracy-vs-reliability gap |
| [2503.14499](https://arxiv.org/abs/2503.14499) — METR | horizon-based capability framing → H50 |
| [2509.09677](https://arxiv.org/abs/2509.09677) — Illusion of Diminishing Returns | self-conditioning → context pruning in the intervention |
| [2310.01798](https://arxiv.org/abs/2310.01798) — LLMs Cannot Self-Correct Yet | why the intervention is not free-form self-critique |
| [2311.08516](https://arxiv.org/abs/2311.08516) — LLMs cannot find reasoning errors | why an external verifier does the error localization |
| [2303.11366](https://arxiv.org/abs/2303.11366) — Reflexion | comparison point, contested against 2310.01798 |
| [2503.13657](https://arxiv.org/abs/2503.13657) — MAST | failure-mode taxonomy for labelling failed episodes |
| [2510.11977](https://arxiv.org/abs/2510.11977) — HAL | multi-run, cost-controlled evaluation methodology |

## Repo map

```
arh/
  config.py          models, K, temperatures, buckets, budget cap — the only place a model is named
  tasks/             schema, three domain suites, wordings + committed paraphrases, perturbations
  agent/             StateGraph ReAct loop, deterministic mock tools, confidence, replay agent
  runner/            EpisodeRecord schema, one episode, resumable multi-arm campaign
  metrics/           pass^k, consistency, predictability, robustness, horizon fit, aggregate
  intervention/      step verifier, env checkpointer, rollback policy
  report/            figures and generated markdown tables
results/             metrics.json, experiment.json, plots/, one sample raw episode
AUDIT.md  EXPERIMENT.md  PROGRESS.md
```

`PROGRESS.md` is the working log, and the bugs in it are the more interesting half
of the record: a recursion limit that silently discarded the intervention arm's
worst episodes, a `struct` perturbation arm that rendered JSON and scored itself a
perfect 1.0, and intervention episodes leaking into the baseline population.

---

*Built by Mohamed Imthiyas. The generated block above is refreshed by
`uv run arh report --inject README.md`; none of its numbers is typed by hand.*
