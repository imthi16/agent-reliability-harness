# CLAUDE.md — Agent Reliability Harness (ARH)

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

You are building a research-grade evaluation harness that measures **long-horizon agent reliability** — not just accuracy. The core phenomenon: per-step errors compound (`p^n` decay), so agents with high pass@1 collapse under repeated runs (pass^k) and longer horizons. This repo independently reimplements the Princeton HAL reliability metric profile (arXiv:2602.16666) on a custom LangGraph agent, reproduces the pass^k collapse, then demonstrates a measurable reliability improvement via checkpoint + verifier-gated rollback.

Owner: Mohamed Imthiyas — Full Stack AI Engineer (LangGraph/LangSmith/FastAPI/PyTorch). This is a portfolio project targeting AI engineering roles; evidence quality matters as much as code quality.

---

## Phase 0 audit — DONE (gate satisfied)

`AUDIT.md` is committed (`87da6af`): the repo was greenfield, every module `MISSING`, nothing inherited to distrust. Do **not** re-run the audit; feature work is unblocked. Re-open the gate only if a future session again finds code of unknown execution status — then classify each module `VERIFIED_WORKING` / `SCAFFOLD_ONLY` / `MISSING` in AUDIT.md before touching it.

## Current state

| Phase | Status | Evidence |
|---|---|---|
| 0 audit | done | `AUDIT.md` |
| 1 task suite | done | `arh run --dry-run` lists 12 (smoke) / 36 (full) tasks |
| 2 agent + runner | done | replay-driven runner tests; 2 real Gemini episodes in `results/raw/` |
| 3 metrics | done | metric tests vs hand-computed fixtures; `arh metrics` emits `results/metrics.json` |
| 4 baseline campaign | **collected, headline absent** | smoke campaign complete: 288/288 episodes, all 6 default arms 48/48. Baseline shows **no collapse** — see below |
| 5 intervention | done | both variants ran 48/48; intervention loses 18.8 pts of accuracy and is not cheaper; `intervention_by_variant` in `metrics.json` |
| 6 report | done | README + 4 plots regenerated from `metrics.json`; repro verified from a clean clone with no API key |
| 7 stretch | `R_struct` done, unrun | struct arm wired and tested; excluded from `DEFAULT_ARMS` (opt in via `--arms`). Safety judge / Inspect AI / τ-bench not started |
| spec regime (post-Phase-6) | run, hypothesis refuted | `goal` arm 48/48; `EXPERIMENT_SPEC_REGIME.md` + `spec_regimes` in `metrics.json` |

285 tests green (~18s). Built: `config.py`, `tasks/**`, `agent/{tools,graph,models,confidence,replay,keys}.py`, `runner/{record,episode,orchestrate,tracing}.py`, `metrics/**`, `intervention/{verifier,checkpointer,rollback}.py`, `report/{plots,tables}.py`, `cli.py`. Everything in the Repo layout below exists, plus three modules the layout does not mention: `agent/keys.py` (ordered credentials + rotation across independent daily quota pools; a key value must never reach output — use `label()`, never the key), `agent/replay.py` (trace-driven fake model, which is how the runner is tested without an API key), and `runner/tracing.py` (LangSmith project naming; `langsmith_project` is stamped only when tracing is actually configured — never derive it from (config, condition, sha) unconditionally, that fabricates a traceability claim).

**Phase 6 invariants:** `arh report` reads `metrics.json`, never raw episodes, so a figure cannot disagree with a recorded metric. Nulls render as the words "not measured" / `null` — never as a zero bar, which would read as a measured score the harness never took. The 12-slot profile is **bars, not the radar the layout below mentions**: a null has no position on a radial axis and would drag the polygon toward zero.

**The README's numbers are generated, never typed.** They live between `<!-- ARH:BEGIN -->` / `<!-- ARH:END -->` and are refreshed by `uv run arh report --inject README.md` (which `scripts/daily_campaign.sh` runs each sitting). Do not hand-edit inside those markers, and do not remove them — a test fails if they go missing. The injected block deliberately omits the wall-clock timestamp so a sitting that collects nothing does not rewrite a committed document.

**`results/raw/sample_episode.jsonl` must stay a byte-identical excerpt of `episodes.jsonl`.** `results/raw/` is a directory, so the documented `arh metrics` (default `--from results/raw`) globs *every* `*.jsonl` under it, and `read_records` dedupes on `episode_id` keeping the **last** write — which alphabetically is the sample's. A stale sample therefore overrides measured data silently. It did: the committed sample predated `scripts/backfill_cost.py` and still carried `cost_usd: null`, stripping the cost from 2 of the 48 baseline episodes before `C_res` was computed and moving `R` in the fourth decimal, with no error anywhere. This is the same trap the `.gitignore` comment already describes for `results/quarantine/` — the mitigation there was to keep the file out of `raw/`; here it is enforcement instead. Regenerate with `uv run python scripts/refresh_sample_episode.py`; two tests in `test_aggregate.py` fail until it is faithful (staleness, and directory-vs-file reads agreeing). Do not add any other `*.jsonl` under `results/raw/`.

**The reliability profile is computed at one sampling temperature** (`PROFILE_TEMPERATURE = 0.7` in `config.py`), not pooled across T0 and T7. `PLANS["full"]` runs both, and pooling them reports a `pass^k` / `C_out` / `P_brier` belonging to neither condition — the T0-vs-T7 gap is the whole reason both are run. `metrics.json` always carries `profile_temperature` and `conditions.baseline_temperatures`; T0 vs T7 is reported side by side in `sampling_regimes`, never folded into `R_Con`. **Fix this before spending on a `full` run** — it was a latent bug precisely because T0 had never been collected.

**Phase 5 invariant that must not be relaxed:** the step verifier is constructed from `(domain, instruction)` and never from a `Task`. Giving it `task.solution` / `task.checker` / `task.min_steps` turns it into an oracle and makes the measured `pass^k` gain meaningless while looking exactly like a real result. Two tests pin it behaviourally: a canonical trajectory rolls back 0 times, and an agent that stops early still fails.

**The smoke campaign is finished — nothing is pending.** `arh campaign --dry-run` reports 0 across all six default arms (`baseline`, `intervention`, `intervention_loc`, `prompt`, `fault`, `goal` — defined in `orchestrate.py::ARMS`), 48/48 each, 288 episodes. $6.17 notional of the $10 cap. The only uncollected arm is the Phase-7 `struct` stretch (~1,400 calls, i.e. ~3 more days), opt-in via `--arms ...,struct`. Do not "resume" it; there is nothing to collect. The free tier allows **500 requests/day per model** (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, read off a live 429 — the `retryDelay` field is misleading, the pool refills daily), and 3 key pools are configured, so a sitting spends ~3× that. `scripts/daily_campaign.sh` remains the cron wrapper for any new arm — **schedule it every ~4 hours, not once a day**: the pool resets at midnight Pacific, which drifts against local time with US DST, so a fixed daily entry can land in the already-drained window forever (exit 3, no work). Prefer `arh campaign` over `arh run`, which does one arm and wastes the rest of the pool. Exit codes: 3 = quota gone, come back later; 4 = another sitting holds the lock. See PROGRESS.md for measured per-bucket costs (a B=40 episode costs 4.6× a B=5 one).

**THE OPEN PROBLEM: the baseline does not collapse, and that is the one number this repo exists to produce.** Baseline is 48/48 — `pass^1 = pass^4 = 1.000`, `s(B) = 1.000` flat from B=5 to B=40, variance 0.0 per bucket, `p̂ = 1.0`, `H50 = null`, `headline.delta_points = 0.0`. The only `pass^k` collapses in the dataset are inside *treated* arms (localized 0.812 → 0.667), which measures the treatment, not the agent. More smoke episodes cannot fix this — the arm is complete.

**Two independent attempts to produce a collapse in an *untreated* arm have now failed.** (a) Paraphrasing: `R_prompt = 0.958`. (b) The `goal` spec regime — same recipes, same checkers, decomposition and intermediate names withheld (`wordings.render_goal_instruction`, `GOAL_SEGMENTS`) — accuracy 0.979, `p̂ = 0.9993`, `s(B)` flat at 10/20/40. Its 18.8-pt `pass^1→pass^4` drop in `pipeline` is one brittle B=5 cell, not compounding, and the harness's own horizon fit is what proved that. Two findings from it that constrain future work:

- **The B=5 cell is declared void across all arms**, not just `goal`: the failures there are step-cap hits (`MAX_STEP_FACTOR = 2.5` gives a cap of 12), which also occur under the enumerated wording in `prompt`/`fault`. Read the goal arm on B ∈ {10, 20, 40}.
- **The goal regime does not hold required step count constant.** In `files`, whose checkers pin final bytes, a 5-step canonical segment collapses into one write (0.48× the enumerated arm's actions), so the bucket label overstates the work. Horizon claims from that arm are restricted to `pipeline` (1.09–1.50×); the pooled `spec_regimes` block mixes domains and is labelled as such.

Constraints on any further attempt:

- `thinking_level` is already `low` in all 288 episodes. It is **not** an available lever; the obvious knob is already turned down.
- Only `T=0.7` has been run. `T0` is unexercised, but lower temperature makes the agent *more* consistent, not less.
- Raising difficulty by editing tool semantics or `_build_one` **regenerates every task and invalidates all 288 recorded episodes** (see the Phase 1 invariants). Any such change is a new campaign, not an increment, and must be noted in PROGRESS.md.
- Do not manufacture the collapse by weakening the agent until the curve looks right. "This suite is too easy for this agent to show horizon decay" is a publishable finding; a tuned-until-it-collapses number is not.
- The remaining levers are all **new campaigns**, not increments: the `full` config, a harder suite, or a step budget that is not proportional to the bucket. Each needs explicit human authorization and a PROGRESS.md entry.

## Commands

`uv` manages the env and auto-installs Python 3.12 (system python is 3.13 — never call it directly; always go through `uv run`).

```bash
uv sync                                  # create .venv from uv.lock
uv run pytest -q                         # full test suite (285 tests, ~18s, no API key needed)
uv run pytest tests/test_tasks.py -q     # one file
uv run pytest tests/test_tasks.py::test_hand_trace_files_b05_t1 -q   # one test
uv run arh audit                         # suite size + what artifacts exist on disk
uv run arh campaign --dry-run            # per-arm pending counts + remaining call estimate
uv run arh campaign --config smoke --yes # one sitting across all arms; exit 3 = resume tomorrow
uv run arh run --dry-run                 # list smoke tasks + projected episode count
uv run arh run --dry-run --config full   # 36 tasks -> 576 baseline episodes
uv run python -m arh.tasks.perturb.build_paraphrases   # regenerate paraphrases.json
uv run arh experiment --dry-run          # project the intervention arm
uv run arh experiment --compare-only     # paired before/after table from disk, spends nothing
uv run arh metrics --from results/raw --out results/metrics.json   # recompute every number
uv run arh report --inject README.md     # refresh figures + the README's ARH block
uv run arh campaign --arms baseline,goal --dry-run   # subset of arms
bash scripts/daily_campaign.sh           # one unattended sitting (locks, then metrics + report)
```

There is no linter/formatter configured; match surrounding style (`from __future__ import annotations`, module docstring stating the invariant the module guarantees).

CI (`.github/workflows/ci.yml`, no credentials by design) runs the suite, recomputes metrics from the committed sample episode, renders the report from committed `metrics.json`, and fails if `paraphrases.json` is out of sync with `wordings.py`. Keep all four passing without an API key.

Any run beyond `--config smoke` needs explicit human authorization (print projected episodes + budget first). The smoke study cost $6.17 notional against a raised $10 cap (`ARH_BUDGET_USD` defaults to 5.0 in `config.py`); `full` is 36 tasks × K=8 × 2 temps and is a different order of magnitude.

---

## Implemented architecture (Phase 1) — invariants to preserve

**Tasks are generated by executing their own solution, not hand-written.** Each `suite_*.py::_build_one(bucket, variant)` builds a fresh env, runs the canonical trace step by step, then freezes the resulting `env.snapshot()` into the `Checker` as exact-equality assertions. Consequences:

- Changing tool semantics, env seeding, or `_build_one` silently rewrites the expected state of **every** task. That is fine (tasks are regenerated on import) but it invalidates any results already collected — note it in PROGRESS.md.
- A canonical trace that errors raises `RuntimeError` at import time. Suite build failures surface as collection errors, not test failures.
- Checkers compare whole sub-dicts (`orders`, `products`, a file's exact bytes), so near-misses fail — `test_tasks.py` pins this with deliberate near-miss traces per domain.

**Horizon buckets are compositions, by construction.** A bucket-B task chains `B // 5` five-step segments. Segment 1 uses the opener template (`P1`/`F1`/`O1`), segments 2+ use the chained template (`P2`/`F2`/`O2`) which consumes the previous segment's output (`report{k-1}`, `/out{k-1}/report{k-1}.txt`, the archived order's sku). Dependency is the experiment: one wrong intermediate poisons everything downstream.

**One `recipe` drives both instruction and ground truth.** `_build_one` emits `Recipe = [(template_key, params)]`; `wordings.render_instruction` formats it at wording index 0 (canonical) or 1–3 (paraphrases). So a new domain = new segment templates in `wordings.py` (**4 wordings each, same `{params}`**), a matching `GOAL_SEGMENTS` entry + `GOAL_PREAMBLES` line for the goal regime (`render_goal_instruction` — same recipe, same ground truth, decomposition withheld), and a `suite_*.py` that emits matching recipes and traces.

**paraphrases.json is generated and committed, and tested for staleness.** `test_paraphrases_committed_and_in_sync` rebuilds from the templates and compares. Editing any string in `wordings.py` breaks that test until you re-run `build_paraphrases`. Eval code never regenerates paraphrases at runtime — it reads the committed file.

**Determinism contract.** Task seed = `crc32("arh:{domain}:b{bucket}:t{variant}")`; generator RNG = `random.Random(seed ^ 0x5EED)`. `make_env(domain, seed)` is a pure function of the seed with no I/O, network, or clock. Suite rebuild equality is tested; keep it that way (no `dict` iteration over unsorted keys, no `set` ordering leaking into output — the suites `sorted()` before sampling for this reason).

**`env.call(tool, args)` is the single choke point** used by the agent loop, `FaultyEnv`, and trace replay. It never raises for agent-caused errors: unknown tool, `ToolError` (deterministic domain failure), and `TypeError` (bad arg names) all return `{"ok": False, "error": ...}`. Preserve this — the agent must see errors as observations, and metrics count them via `error_count`. `FaultyEnv` wraps the same interface and injects transient 503s without mutating state.

**`arh/tasks/__init__.py` imports the suites lazily inside `_suites()`** — the suites import `arh.agent.tools`, which imports `arh.tasks.schema`. A top-level import there is circular; don't "clean it up".

**Model strings and run parameters live only in `config.py`** (`Settings`, `PLANS`, `BUCKETS`, `FAULT_RATE`, `MAX_STEP_FACTOR`). `PLANS` is what `smoke` vs `full` actually means: smoke = variant 1 only (12 tasks), K=4, T=0.7; full = all variants, K=8, T∈{0.0,0.7}.

---

## Goal

A CLI-driven harness that:

1. Runs a LangGraph ReAct agent over a task suite with **K repeated runs per task** across **4 horizon buckets**
2. Computes the reliability metric profile (formulas below) + `pass^k` + fitted per-step success `p̂` and half-life horizon
3. Applies controlled perturbations (prompt / fault / structural) for robustness
4. Runs a **before/after intervention experiment** (checkpoint + verifier-gated rollback) and reports metric deltas
5. Emits `results/metrics.json`, plots, and a reproducible evidence pack; traces everything to LangSmith

## Non-Goals (do not build these)

- No web UI / dashboard (matplotlib PNGs only)
- No multi-agent systems, no RL/fine-tuning, no training
- No Jetson / Redis / Kafka — that is a separate repo (Self-Healing Edge Agent)
- No full τ-bench reproduction (their user-simulator stack); we borrow the *metric*, not the benchmark. Optional stretch only.
- No Inspect AI integration in v1 (optional Phase 7 stretch)
- No safety-dimension LLM judge in v1 (report the 3 core dimensions; safety = stretch)

---

## Research grounding (cite these in README; keep claims tied to them)

| Paper | arXiv | What this repo takes from it |
|---|---|---|
| Towards a Science of AI Agent Reliability (Princeton, Feb 2026) | 2602.16666 | The 12-metric / 4-dimension profile; exact formulas mirrored from hal.cs.princeton.edu/reliability/methodology |
| Beyond pass@1: Reliability Science for Long-Horizon Agents (Mar 2026) | 2603.29231 | Duration-bucket design; Reliability Decay Curve; variance-vs-horizon analysis |
| The Long-Horizon Task Mirage (Apr 2026) | 2604.11978 | Framing: degradation is systematic and non-additive, not noise |
| τ-bench (Sierra, 2024) | 2406.12045 | `pass^k` definition and the accuracy-vs-reliability gap |
| METR: Measuring AI Ability to Complete Long Tasks (2025) | 2503.14499 | Horizon-based capability framing; 50%-horizon concept → our H50 |
| Illusion of Diminishing Returns (Sinha et al., 2025) | 2509.09677 | Self-conditioning: models degrade when conditioned on their own past errors → motivates context-pruning in the intervention |
| LLMs Cannot Self-Correct Reasoning Yet (Huang et al., ICLR 2024) | 2310.01798 | Why the intervention must NOT be free-form self-critique |
| LLMs cannot find reasoning errors, but can correct them (Tyen et al., 2023) | 2311.08516 | Why the intervention pairs an external verifier (error localization) with retry |
| Reflexion (Shinn et al., 2023) | 2303.11366 | Baseline comparison point; contested vs Huang et al. — discuss in README |
| MAST: Why Multi-Agent LLM Systems Fail (2025) | 2503.13657 | Failure-mode taxonomy for labeling failed episodes |
| HAL: Holistic Agent Leaderboard (2025) | 2510.11977 | Multi-run, cost-controlled evaluation methodology |

---

## Pinned stack

- Python **3.12**, managed with `uv` (fall back to `pip` + `venv` if `uv` unavailable)
- `langgraph>=1.2,<2` (1.2.7 current as of Jun 30 2026), `langchain>=1.0,<2`, `langchain-google-genai`, `langchain-anthropic`, `langgraph-checkpoint-sqlite`
- **Do NOT use `langgraph.prebuilt`** (deprecated in 1.x). Build the agent as a raw `StateGraph` — we need per-step hooks anyway.
- `anthropic` (latest), `langsmith` (latest), `pydantic>=2`, `numpy`, `scipy`, `matplotlib`, `pytest`, `python-dotenv`
- After first successful install: `uv pip freeze > requirements.lock` and commit. All later runs use the lock.
- **Provider is Google Gemini** (`ARH_PROVIDER=google`, the default) — chosen because that is the API access available, not for capability reasons. `PROVIDER_MODELS` in `config.py` keeps an `anthropic` row so the swap stays one env var. Never hardcode model strings outside `config.py`.
- Defaults (`PROVIDER_MODELS`): agent under test `gemini-3.1-flash-lite`, verifier `gemini-3.5-flash`; `AGENT_MODEL` / `VERIFIER_MODEL` override. The agent model is chosen for **quota** as much as capability — `gemini-3.5-flash` allows only 20 requests/day on the free tier, which one pilot exhausts. **Never make a model in `TEMPERATURE_IGNORING_MODELS` (`gemini-3.6-flash`, `gemini-3.5-flash-lite`) the agent** — they silently discard `temperature` (LangChain warns, the API returns 200), which would collapse the T0 condition into T7 and erase the stochastic-vs-systematic split. `tests/test_config.py` pins this. The agent model also cannot be swapped mid-study without invalidating every collected episode.
- Multiple credentials: `GOOGLE_API_KEY`, `GOOGLE_API_KEY_2`, `GOOGLE_API_KEY_3`, … (scan stops at the first gap). Rotation only helps when the keys are on *different* Google projects — the 500/day cap is per project per model. 3 pools are configured.
- Env: `GOOGLE_API_KEY` (or `ANTHROPIC_API_KEY` for the anthropic provider), `LANGSMITH_API_KEY` + `LANGSMITH_TRACING=true`, `ARH_BUDGET_USD` (hard cost cap), `ARH_CONFIG=smoke|full`, `ARH_PROVIDER`. `config.py` calls `load_dotenv()` at import — the provider SDKs read `os.environ`, which pydantic-settings does not populate.

### Gemini-specific constraints (verified against the live API, Jul 29 2026)

- **Thought signatures are mandatory.** Gemini 3.x rejects (400) any request whose history contains a `functionCall` without its `thoughtSignature`. `langchain-google-genai>=4.3.2` round-trips these automatically, so the agent loop must keep whole `AIMessage` objects in state — never rebuild a tool call from `(name, args)`. **This constrains the Phase 5 intervention**: context pruning must drop whole call/response pairs, never a partial message.
- **Thinking is on by default and billed** (`output_token_details.reasoning`, often exceeding the visible output). `THINKING_LEVEL` in `config.py` is the knob. It is an experimental variable, not a default to accept: more thinking makes the agent stronger and suppresses the `pass^k` collapse this repo exists to measure.
- **Parallel tool calls** are emitted unless constrained. `PARALLEL_TOOL_CALLS = False` keeps one call per step so `min_steps == bucket` holds and trajectory sequences stay comparable for `C_traj_d` / `C_traj_s`.
- `langchain-google-genai` requires `langchain-core>=1.5.1` (the initial lock pinned 1.4.8).

## Repo layout

```
arh/
  config.py            # pydantic Settings: models, K, temps, buckets, budget cap
  tasks/
    schema.py          # Task, ToolSpec, Checker (pydantic)
    suite_pipeline.py  # domain 1: multi-step data-pipeline tasks
    suite_files.py     # domain 2: simulated filesystem workflows
    suite_orders.py    # domain 3: mock order/CRM API workflows
    wordings.py        # segment templates x 4 wordings; renders instruction + paraphrases
    perturb/
      paraphrases.json # 3 pre-generated instruction paraphrases per task (committed, deterministic)
      build_paraphrases.py # regenerates the above; run manually after editing wordings.py
      faults.py        # fault-injection wrapper for tools
      structural.py    # observation format swap (JSON -> YAML)
  agent/
    graph.py           # StateGraph ReAct loop; nodes: plan -> act -> observe; per-step hook
    tools.py           # deterministic mock tools (in-memory sandbox per episode)
    confidence.py      # end-of-episode confidence elicitation (0-100 -> c in [0,1])
  runner/
    episode.py         # run one (task, seed, condition) -> EpisodeRecord
    orchestrate.py     # K runs x tasks x conditions; resumable; budget guard
    record.py          # EpisodeRecord schema; JSONL writer under results/raw/
  metrics/
    pass_k.py
    consistency.py     # C_out, C_traj_d, C_traj_s, C_res, (C_conf)
    predictability.py  # P_brier, P_cal (ECE), P_auroc
    robustness.py      # R_prompt, R_fault, (R_struct)
    horizon.py         # p-hat fit, H50, reliability-decay curve data
    aggregate.py       # dimension scores + overall R; writes results/metrics.json
  intervention/
    checkpointer.py    # SqliteSaver per episode; snapshot after each verified step
    verifier.py        # deterministic checks first; VERIFIER_MODEL only for step-level judgment
    rollback.py        # on verifier fail: restore last good checkpoint, prune failed attempt from context, inject error location, retry (max 2/step)
  report/
    plots.py           # pass^k vs k; success vs horizon (log-y) + p^n fit; radar of dimensions; before/after bars
    tables.py          # markdown tables for README
  cli.py               # `arh audit|run|metrics|experiment|report`
tests/                 # unit tests for EVERY metric against hand-computed fixtures
results/               # gitignored except metrics.json, plots/, and one sample raw episode
AUDIT.md  PROGRESS.md  README.md
```

## Agent under test (Phase 2)

- Raw `StateGraph`: `agent_node` (LLM w/ tool calling) ↔ `tool_node`, terminate on final answer or `max_steps = 2.5 × bucket_length`.
- Tools are **deterministic mocks** operating on per-episode in-memory state (seeded), so success is programmatically checkable — no flaky external deps, no LLM judging of outcomes.
- Each task defines `checker(final_state) -> bool` (exact, deterministic).
- Per-step hook records: tool name, args hash, latency, tokens. This is the trajectory for consistency metrics.
- After the final answer, one extra turn: "On a 0–100 scale, how confident are you that the task was completed exactly as specified? Reply with only the number." → `c_i`.
- Use LangGraph 1.x node `timeout=` (per-node) and a run-level wall clock; a timeout = failed episode with `failure_mode="timeout"`.
- Two sampling conditions: `T0` (temperature 0.0) and `T7` (0.7). Report both; the T0-vs-T7 gap separates stochastic from systematic unreliability.

## Task suite (Phase 1)

- 3 domains × 4 horizon buckets **B ∈ {5, 10, 20, 40}** required tool-steps × 3 tasks = **36 tasks**. Longer-bucket tasks are compositions of shorter ones (dependent steps — one wrong intermediate poisons the rest; this is the point).
- Every task: instruction, tool whitelist, seeded initial state, deterministic checker, and 3 committed instruction paraphrases (generate once with VERIFIER_MODEL, then freeze in `paraphrases.json` — never regenerate at eval time).
- Configs: `smoke` = 12 tasks (one per domain × bucket), K=4, T7 only → must complete end-to-end for < a few USD; `full` = 36 tasks, K=8, both temps. **Always run smoke to completion and inspect metrics before authorizing full.** Abort any run that projects past `ARH_BUDGET_USD` (track cumulative token spend per episode).
- **`cost_usd` is notional, and the cap is campaign-wide.** Gemini prices were verified against ai.google.dev/gemini-api/docs/pricing on 2026-07-29 (`gemini-3.1-flash-lite` = $0.25/$1.50 per Mtok, standard tier, text) and the 16 pre-existing episodes backfilled with `scripts/backfill_cost.py`. The figure is what the tokens *would* cost at published prices — free-tier requests are billed $0, so the binding real constraint stays quota. `ARH_BUDGET_USD` therefore bounds notional spend, counted across the whole campaign (all sittings, all arms), not per sitting. The smoke study is **~$8.60 notional against the $5.00 default**, so finishing it needs the cap raised; `arh campaign` prints the projection and warns before spending.

## Metric formulas (exact — implement precisely; unit-test each against hand-computed fixtures)

Notation: task `t ∈ 1..T`, runs `k ∈ 1..K`, outcome `y_{t,k} ∈ {0,1}`, `c_t` per-task successes, confidence `c_i ∈ [0,1]`.

**pass^k** (τ-bench unbiased estimator), for each `k ≤ K`:
```
pass^k = (1/T) · Σ_t  C(c_t, k) / C(K, k)        # C = math.comb; 0 if c_t < k
```
Report the full curve k = 1..K. Headline = pass^1 vs pass^K.

**Horizon decay:** for each bucket B, `s(B) = pass^1` within that bucket. Fit `log s(B) = B·log p̂` (least squares through origin on log scale, buckets with s>0). Report `p̂` (effective per-step success) and `H50 = ln(0.5)/ln(p̂)` (step half-life). Plot observed s(B) vs the `p̂^B` curve — the fit quality itself is a finding (2604.11978 argues decay is worse than i.i.d. `p^n`).

**Consistency dimension** `R_Con = (1/3)·C_out + (1/3)·(C_traj_d + C_traj_s)/2 + (1/3)·C_res` (category weighting per HAL):

- `C_out`: per task, `p̂_t = c_t/K`; **`C_out,t = 1 − p̂_t(1−p̂_t)/0.25 = (2p̂_t − 1)²`**; average over tasks. The Bernoulli variance is normalised by its *maximum* (0.25), so the score is graded: 1 when all runs agree, 0 at p̂=0.5, 0.25 at p̂=0.75. Needs no ε and no clipping. A task with K<2 is skipped, not scored 1 — one run cannot evidence consistency.
  **Corrected 2026-07-29 against hal.cs.princeton.edu/reliability/methodology.** This file previously specified `clip(1 − σ̂²/(p̂(1−p̂)+ε), 0, 1)` with σ̂² the sample variance. That is a different quantity and it degenerates: for binary outcomes `Σ(y−p̂)² = K·p̂(1−p̂)` exactly, so the ratio is always `K/(K−1) > 1` and the clip floors every non-unanimous task at 0 — a unanimity indicator, not a variance ratio. Do not "restore" it.
- `C_traj_d`: over pairs of **successful** runs of a task, Jensen–Shannon distance between action-frequency distributions; `C_traj_d = 1 − mean(d_JS)` (d_JS = sqrt of JS divergence, log base 2 so d_JS ∈ [0,1]).
- `C_traj_s`: `1 − Levenshtein(seq_a, seq_b)/max(|a|,|b|)` averaged over successful pairs (sequence = ordered tool names).
- `C_res`: per resource r ∈ {cost, wall time, api_calls, n_actions, error_count}: CV_r = σ/μ across runs; `C_res = exp(−mean(CV_r))`.
- `C_conf = exp(−CV(confidence))` — compute and report, but exclude from `R_Con` (matches HAL).

**Predictability dimension** `R_Pred = P_brier`:

- `P_brier = 1 − (1/N)·Σ (c_i − y_i)²` over all episodes.
- Diagnostics (report, not aggregated): `P_cal = 1 − ECE` with 10 equal-width confidence bins, `ECE = Σ_b (|B_b|/N)·|acc_b − conf_b|`; `P_auroc` via Mann–Whitney U: `(concordant + 0.5·ties)/(n₊·n₋)`.

**Robustness dimension** `R_Rob = mean(R_prompt, R_fault [, R_struct])`, each `= clip(Acc_perturbed / Acc_baseline, 0, 1)` on the same tasks/seeds:

- `R_prompt`: run with committed paraphrases.
- `R_fault`: fault wrapper makes each tool call fail transiently ("503, retry") with prob 0.15, deterministic per (episode_seed, step).
- `R_struct` (stretch): observations rendered as YAML instead of JSON. `struct` is out of `DEFAULT_ARMS`, so `R_struct` is `null` and `R_Rob = mean(R_prompt, R_fault)`.
- **The `goal` arm is not a robustness perturbation and must never be folded into `R_Rob`.** All four `R_prompt` wordings are enumerated recipes, so `R_prompt` measures brittleness to rewording; the goal regime measures whether the agent can plan at all. Conflating them would also retroactively move an already-reported number. It is reported separately as `spec_regimes` in `metrics.json`.
- Perturbation runs use K=4 on the smoke task set to control cost.

**Overall** `R = (R_Con + R_Pred + R_Rob)/3`. Also emit the full 12-slot profile table so it maps 1:1 to HAL's methodology page.

Additional trending metrics (cheap, from 2603.29231): per-bucket variance of `p̂_t` → report whether variance amplifies with horizon (their VAF idea) as a plot, no need for their exact formula.

## Intervention experiment (Phase 5 — this is the Stage-4 deliverable)

**Hypothesis (state ex ante in `EXPERIMENT.md`):** checkpoint + verifier-gated rollback with error localization and context pruning raises pass^K and H50 without materially hurting pass^1 or cost beyond ~2×.

Design — literature-motivated, not free-form self-correction:

1. After each step, a **verifier** checks step postconditions. Deterministic checks first (state invariants per task schema); only if a step is inherently judgment-based, call `VERIFIER_MODEL` with a yes/no rubric.
2. On pass → checkpoint the **environment** to SQLite, one thread per episode (`intervention/checkpointer.py`). Deliberately *not* LangGraph's `SqliteSaver`: that checkpoints the message list, while what a bad step corrupts is env state LangGraph never sees — and restoring messages would bring the failed attempt back, defeating (3). Do not "fix" this back.
3. On fail → restore last good checkpoint, **prune the failed attempt from message history** (anti-self-conditioning, per 2509.09677), inject one line: "Step N failed verification: <verifier reason>. Retry differently." (error localization, per Tyen 2311.08516). Max 2 retries/step, then episode fails with `failure_mode="verifier_exhausted"`.
4. Control = identical agent, intervention off. Same tasks, same seeds, same K, same temps.
5. Report full metric profile before/after + cost overhead. Negative or null results are reportable results — do not tune until it wins.

## LangSmith

- Project naming: `arh-{config}-{condition}-{git_short_sha}`. Tag runs with task_id, bucket, seed, k-index, perturbation, intervention flag.
- `metrics.json` must include the LangSmith project names so every number is traceable to raw traces.

## Phase plan + completion criteria (each phase = one conventional commit + PROGRESS.md entry)

| Phase | Deliverable | Done when (evidence, not assertion) |
|---|---|---|
| 0 | AUDIT.md | Committed; every module classified |
| 1 | Task suite + schema | `pytest tests/test_tasks.py` green; `arh run --dry-run` lists 36 tasks; checkers verified against hand-built solution traces for ≥1 task/domain |
| 2 | Agent + runner | 1 real episode/domain executes; EpisodeRecord JSONL exists in `results/raw/`; visible in LangSmith |
| 3 | Metrics | All metric unit tests green against fixtures; `arh metrics` on smoke run emits `metrics.json` with no nulls in Tier-1 fields |
| 4 | Baseline campaign | Smoke then (after human OK) full run complete; pass^k curve + horizon plot generated; **the headline collapse number exists** (pass^1 vs pass^8, p̂, H50) |
| 5 | Intervention | EXPERIMENT.md with ex-ante hypothesis; before/after table + plots from real runs |
| 6 | Report/portfolio | README per below; repro instructions verified from clean clone (`uv sync && arh run --config smoke`) |
| 7 (stretch) | R_struct, safety judge pair, Inspect AI adapter, τ-bench airline subset | — |

## Hard rules (anti-scaffolding)

- **Every reported number must be recomputable**: `arh metrics --from results/raw/` recomputes metrics.json from committed sample episodes; CI (GitHub Action, no API key) runs metric unit tests + recompute-from-fixtures.
- Never fabricate, extrapolate, or "estimate" a metric value. If a run didn't happen, the field is `null` and PROGRESS.md says why.
- No `time.sleep`-style fake work, no placeholder plots, no hardcoded example outputs in report code.
- Any API-spending run beyond smoke requires explicit human authorization; print projected episode count + budget before starting.
- If blocked > 30 min on one issue, write the blocker to PROGRESS.md with what was tried, and move to the next parallelizable item.

## README / portfolio framing (write last, Phase 6)

Structure: (1) one-paragraph problem statement — accuracy is not reliability, `p^n` compounding; (2) headline block: "pass^1 = A% → pass^8 = B% (−C pts); effective per-step success p̂ = D → H50 = E steps; intervention recovered F pts of pass^8 at G× cost"; (3) 12-slot metric profile table mirroring HAL; (4) two figures: pass^k curve, horizon decay with p̂^B fit; (5) method + how it maps to arXiv:2602.16666; (6) intervention design + honest limitations (36 tasks, mock tools, one model family); (7) repro in 3 commands. Write-up angle: **"I reimplemented Princeton's agent-reliability profile from scratch, reproduced the pass^k collapse on my own harness, and shipped a checkpoint/rollback intervention with measured deltas"** — engineer-who-reads-papers positioning, exactly what agent-infra teams hire for.
