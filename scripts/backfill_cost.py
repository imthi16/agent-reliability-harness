"""Recompute `cost_usd` on already-recorded episodes from their stored tokens.

Why this is not fabricating data: `cost_usd` is a *derived* field,
`input_tokens x price_in + output_tokens x price_out`. The token counts are the
recorded evidence and are not touched; only the derived value is filled in, using
the prices in `PRICES_USD_PER_MTOK`. Episodes collected before those prices were
verified stored `None` rather than a guess (CLAUDE.md forbids estimated metric
values), so this is the retroactive recomputation that decision was designed to
allow.

Why it matters rather than being cosmetic: `cost_usd` is one of the five resources
in `C_res`, and `c_res` skips `None` values. A task with two pre-pricing runs and
two post-pricing runs would compute its cost CV over half its runs — a
variability estimate on a non-random subset, which is worse than having no cost
term at all. Backfilling makes the resource uniformly available.

Idempotent and narrow: records that already carry a cost are left alone, models
with no verified price stay `None`, and no other field is written. Run:

    uv run python scripts/backfill_cost.py results/raw/episodes.jsonl
    uv run python scripts/backfill_cost.py --dry-run results/raw/episodes.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from arh.runner.episode import PRICES_USD_PER_MTOK, cost_usd


def backfill(path: Path, *, dry_run: bool = False) -> dict:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records = [json.loads(line) for line in lines]

    filled, already, unpriced = 0, 0, 0
    unpriced_models: set[str] = set()
    total = 0.0

    for rec in records:
        if rec.get("cost_usd") is not None:
            already += 1
            total += rec["cost_usd"]
            continue
        model = rec.get("agent_model", "")
        if model not in PRICES_USD_PER_MTOK:
            unpriced += 1
            unpriced_models.add(model)
            continue
        value = cost_usd(model, rec.get("input_tokens", 0), rec.get("output_tokens", 0))
        rec["cost_usd"] = value
        total += value or 0.0
        filled += 1

    if filled and not dry_run:
        # Write via a temp file so an interrupted run cannot truncate the evidence.
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in records))
        tmp.replace(path)

    return {"episodes": len(records), "filled": filled, "already_priced": already,
            "unpriced": unpriced, "unpriced_models": sorted(unpriced_models),
            "total_cost_usd": total}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, nargs="?",
                        default=Path("results/raw/episodes.jsonl"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.path.exists():
        print(f"no such file: {args.path}", file=sys.stderr)
        return 2

    summary = backfill(args.path, dry_run=args.dry_run)
    verb = "would fill" if args.dry_run else "filled"
    print(f"{args.path}: {summary['episodes']} episodes")
    print(f"  {verb}: {summary['filled']}")
    print(f"  already priced: {summary['already_priced']}")
    print(f"  left null (no verified price): {summary['unpriced']}"
          + (f" {summary['unpriced_models']}" if summary["unpriced_models"] else ""))
    print(f"  total cost across priced episodes: ${summary['total_cost_usd']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
