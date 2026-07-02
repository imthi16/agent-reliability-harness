# CLAUDE.md — Agent Reliability Harness (ARH)

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

You are building a research-grade evaluation harness that measures **long-horizon agent reliability** — not just accuracy. The core phenomenon: per-step errors compound (`p^n` decay), so agents with high pass@1 collapse under repeated runs (pass^k) and longer horizons. This repo independently reimplements the Princeton HAL reliability metric profile (arXiv:2602.16666) on a custom LangGraph agent, reproduces the pass^k collapse, then demonstrates a measurable reliability improvement via checkpoint + verifier-gated rollback.

Owner: Mohamed Imthiyas — Full Stack AI Engineer (LangGraph/LangSmith/FastAPI/PyTorch). This is a portfolio project targeting AI engineering roles; evidence quality matters as much as code quality.

---

## PHASE 0 — MANDATORY AUDIT (do this before ANY other work)

Prior sessions produced code whose execution status is unverified. **You may not write or modify feature code until `AUDIT.md` exists at repo root.**

Run and record:

```bash
git log --oneline -30
find . -name "*.py" | xargs wc -l | sort -rn | head -30
grep -rn "def pass_hat_k\|def pass_k\|pass\^k\|comb(" --include="*.py" .
grep -rn "TODO\|FIXME\|NotImplementedError\|pass  # \|raise NotImplemented" --include="*.py" .
pytest -x -q 2>&1 | tail -20           # do the tests even run?
ls results/ runs/ 2>/dev/null           # any real output artifacts?
python -c "import json,glob; print(len(glob.glob('results/**/*.json', recursive=True)))"
```

Then classify **every module** in `AUDIT.md` as one of:

- `VERIFIED_WORKING` — has passing tests AND produced a real artifact (episode log, metric JSON) you can open
- `SCAFFOLD_ONLY` — imports/classes exist, but no executed output or failing tests
- `MISSING` — referenced in docs/specs but absent

Also record: does `results/` contain any episode logs from real API calls? Does LangSmith show runs (`langsmith` SDK: list runs for project `arh-*` if `LANGSMITH_API_KEY` is set)? If the repo is empty/new, `AUDIT.md` says so in one line and you proceed to Phase 1.

**Gate:** `AUDIT.md` committed → only then continue. Anything `SCAFFOLD_ONLY` gets rebuilt to this spec, not trusted.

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
- `langgraph>=1.2,<2` (1.2.7 current as of Jun 30 2026), `langchain>=1.0,<2`, `langchain-anthropic`, `langgraph-checkpoint-sqlite`
- **Do NOT use `langgraph.prebuilt`** (deprecated in 1.x). Build the agent as a raw `StateGraph` — we need per-step hooks anyway.
- `anthropic` (latest), `langsmith` (latest), `pydantic>=2`, `numpy`, `scipy`, `matplotlib`, `pytest`, `python-dotenv`
- After first successful install: `uv pip freeze > requirements.lock` and commit. All later runs use the lock.
- Models via env, defaults: `AGENT_MODEL=claude-haiku-4-5-20251001` (agent under test — cheap, high-volume), `VERIFIER_MODEL=claude-sonnet-4-6` (verifier in the intervention only). Never hardcode model strings outside `config.py`.
- Env: `ANTHROPIC_API_KEY`, `LANGSMITH_API_KEY` + `LANGSMITH_TRACING=true`, `ARH_BUDGET_USD` (hard cost cap), `ARH_CONFIG=smoke|full`.

## Repo layout

```
arh/
  config.py            # pydantic Settings: models, K, temps, buckets, budget cap
  tasks/
    schema.py          # Task, ToolSpec, Checker (pydantic)
    suite_pipeline.py  # domain 1: multi-step data-pipeline tasks
    suite_files.py     # domain 2: simulated filesystem workflows
    suite_orders.py    # domain 3: mock order/CRM API workflows
    perturb/
      paraphrases.json # 3 pre-generated instruction paraphrases per task (committed, deterministic)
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

## Metric formulas (exact — implement precisely; unit-test each against hand-computed fixtures)

Notation: task `t ∈ 1..T`, runs `k ∈ 1..K`, outcome `y_{t,k} ∈ {0,1}`, `c_t` per-task successes, confidence `c_i ∈ [0,1]`.

**pass^k** (τ-bench unbiased estimator), for each `k ≤ K`:
```
pass^k = (1/T) · Σ_t  C(c_t, k) / C(K, k)        # C = math.comb; 0 if c_t < k
```
Report the full curve k = 1..K. Headline = pass^1 vs pass^K.

**Horizon decay:** for each bucket B, `s(B) = pass^1` within that bucket. Fit `log s(B) = B·log p̂` (least squares through origin on log scale, buckets with s>0). Report `p̂` (effective per-step success) and `H50 = ln(0.5)/ln(p̂)` (step half-life). Plot observed s(B) vs the `p̂^B` curve — the fit quality itself is a finding (2604.11978 argues decay is worse than i.i.d. `p^n`).

**Consistency dimension** `R_Con = (1/3)·C_out + (1/3)·(C_traj_d + C_traj_s)/2 + (1/3)·C_res` (category weighting per HAL):

- `C_out`: per task, `p̂_t = c_t/K`, sample variance `σ̂²_t = Σ(y−p̂_t)²/(K−1)`; `C_out,t = clip(1 − σ̂²_t/(p̂_t(1−p̂_t)+ε), 0, 1)`; average over tasks. (ε=1e-9; if p̂_t ∈ {0,1}, score = 1.)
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
- `R_struct` (stretch): observations rendered as YAML instead of JSON.
- Perturbation runs use K=4 on the smoke task set to control cost.

**Overall** `R = (R_Con + R_Pred + R_Rob)/3`. Also emit the full 12-slot profile table so it maps 1:1 to HAL's methodology page.

Additional trending metrics (cheap, from 2603.29231): per-bucket variance of `p̂_t` → report whether variance amplifies with horizon (their VAF idea) as a plot, no need for their exact formula.

## Intervention experiment (Phase 5 — this is the Stage-4 deliverable)

**Hypothesis (state ex ante in `EXPERIMENT.md`):** checkpoint + verifier-gated rollback with error localization and context pruning raises pass^K and H50 without materially hurting pass^1 or cost beyond ~2×.

Design — literature-motivated, not free-form self-correction:

1. After each step, a **verifier** checks step postconditions. Deterministic checks first (state invariants per task schema); only if a step is inherently judgment-based, call `VERIFIER_MODEL` with a yes/no rubric.
2. On pass → `SqliteSaver` checkpoint (LangGraph checkpointer, thread per episode).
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
