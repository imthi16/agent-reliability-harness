# PROGRESS.md

## Phase 0 — Audit (2026-07-03)

- Ran the mandated audit: repo is greenfield (single "Initial commit" containing a 2-line README; zero Python files, no tests, no `results/` artifacts, no LangSmith runs). Every module in the spec is `MISSING` — nothing to trust or rebuild; everything gets built fresh to spec. See AUDIT.md for command-level evidence.
- Committed AUDIT.md (gate satisfied) together with CLAUDE.md, which was previously untracked.
- Environment gaps to resolve at the start of Phase 1: install `uv` (absent) and Python 3.12 (system has 3.13.1); `ANTHROPIC_API_KEY` / `LANGSMITH_API_KEY` are unset and become necessary in Phase 2.
- Next: Phase 1 — task schema + 36-task suite (3 domains × 4 horizon buckets × 3 tasks), deterministic checkers, committed paraphrases; done when `pytest tests/test_tasks.py` is green and `arh run --dry-run` lists 36 tasks.
