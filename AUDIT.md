# AUDIT.md — Phase 0 audit (2026-07-03)

**Repo is greenfield — there is no prior code to classify; every module in the CLAUDE.md spec is `MISSING`. Proceed to Phase 1.**

Evidence (commands from CLAUDE.md Phase 0, run 2026-07-03):

- `git log --oneline -30` → single commit `1d2e4e8 Initial commit`, which adds only the 2-line `README.md`
- `find . -name "*.py"` → 0 files; the greps for `pass_hat_k` / `comb(` / `TODO` / `NotImplementedError` therefore match nothing
- `pytest` → not installed; no `tests/` directory exists
- `results/` and `runs/` → do not exist; 0 JSON artifacts (`glob('results/**/*.json')` has nothing to search)
- LangSmith: `LANGSMITH_API_KEY` unset in this shell, and no code has ever executed → no `arh-*` runs to check

Environment notes for Phase 1 setup (observed, not blocking the audit):

- System `python3` is 3.13.1; spec pins **3.12** — install via `uv python install 3.12` (or equivalent)
- `uv` is not installed → install it first, or use the spec's `pip` + `venv` fallback
- `ANTHROPIC_API_KEY` / `LANGSMITH_API_KEY` unset — required from Phase 2 onward, not for Phase 1
- Model IDs pinned in the spec verified against current Anthropic model docs: `claude-haiku-4-5-20251001` (full ID for Haiku 4.5) and `claude-sonnet-4-6` (active alias, correctly used without a date suffix) — both valid
