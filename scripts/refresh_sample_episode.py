"""Rewrite `results/raw/sample_episode.jsonl` as a faithful excerpt of the campaign.

**The invariant this script exists to guarantee: the sample is a copy of real
records, never a stale variant of them.**

Why it has to be enforced rather than assumed. `results/raw/` is a *directory*, so
the documented `arh metrics` (default `--from results/raw`) globs every `*.jsonl`
under it — `episodes.jsonl` and `sample_episode.jsonl` both. `read_records`
deduplicates on `episode_id` keeping the **last** write, and `sorted()` puts
`episodes.jsonl` before `sample_episode.jsonl`, so the sample's copy of a shared
episode *wins*.

That is exactly what went wrong: the committed sample predated
`scripts/backfill_cost.py`, so its two records still carried `cost_usd: null`.
Two of the 48 baseline episodes therefore lost their cost before `C_res` was
computed, moving `C_res` 0.8477 -> 0.8505 and `R` 0.96374 -> 0.96405 in the
committed metrics.json. Nothing errored. A committed illustrative artifact was
silently overriding measured data.

Keeping the sample byte-identical to its counterparts makes the shadowing
*harmless by construction* — last-write-wins produces the same numbers either
way — rather than relying on anyone remembering this file exists.
`tests/test_aggregate.py::test_sample_episode_file_is_not_stale` fails until it is.

The episode ids are read from the existing sample, not chosen here: CI recomputes
metrics from this file alone, and swapping in different episodes would silently
change what that step exercises.

    uv run python scripts/refresh_sample_episode.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RAW = Path("results/raw")
EPISODES = RAW / "episodes.jsonl"
SAMPLE = RAW / "sample_episode.jsonl"


def main() -> int:
    if not EPISODES.exists() or not SAMPLE.exists():
        print(f"need both {EPISODES} and {SAMPLE}", file=sys.stderr)
        return 1

    wanted = [json.loads(line)["episode_id"]
              for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Last write wins here too, matching read_records: if the campaign re-ran an
    # episode, the excerpt must show the record the metrics actually used.
    by_id = {}
    for line in EPISODES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            by_id[record["episode_id"]] = line

    missing = [eid for eid in wanted if eid not in by_id]
    if missing:
        print("not present in episodes.jsonl: " + ", ".join(missing), file=sys.stderr)
        return 2

    SAMPLE.write_text("".join(by_id[eid] + "\n" for eid in wanted), encoding="utf-8")
    print(f"wrote {len(wanted)} record(s) to {SAMPLE}")
    for eid in wanted:
        print(f"  {eid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
