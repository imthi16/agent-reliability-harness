"""ARH command-line interface: arh audit|run|metrics|experiment|report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from arh.config import PLANS, get_settings
from arh.tasks import load_suite, select_tasks


def _cmd_audit(_args) -> int:
    suite = load_suite()
    results = Path("results")
    raw = sorted(results.glob("raw/*.jsonl")) if results.exists() else []
    print(f"task suite: {len(suite)} tasks "
          f"({len({t.domain for t in suite})} domains x {len({t.bucket for t in suite})} buckets "
          f"x {len({t.variant for t in suite})} variants)")
    print(f"results/: {'present' if results.exists() else 'absent'}; raw episode files: {len(raw)}")
    print(f"metrics.json: {'present' if (results / 'metrics.json').exists() else 'absent'}")
    return 0


def _cmd_run(args) -> int:
    config = args.config or get_settings().arh_config
    plan = PLANS[config]
    tasks = select_tasks(config)
    if args.dry_run:
        print(f"{'task_id':<20} {'bucket':>6} {'steps':>5} {'tools':>5} {'paraphrases':>11}")
        for t in tasks:
            print(f"{t.task_id:<20} {t.bucket:>6} {t.min_steps:>5} "
                  f"{len(t.tool_whitelist):>5} {len(t.paraphrases):>11}")
        episodes = len(tasks) * plan.k_runs * len(plan.temperatures)
        print(f"\n{len(tasks)} tasks selected (config={config}; full suite = {len(load_suite())} tasks)")
        print(f"plan: K={plan.k_runs}, temperatures={list(plan.temperatures)} "
              f"-> {episodes} baseline episodes")
        return 0
    print("arh run: the episode runner lands in Phase 2; only --dry-run is available now.",
          file=sys.stderr)
    return 2


def _not_yet(phase: str):
    def cmd(_args) -> int:
        print(f"not implemented yet — arrives in {phase}.", file=sys.stderr)
        return 2

    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arh", description="Agent Reliability Harness")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("audit", help="summarize suite and result artifacts").set_defaults(fn=_cmd_audit)

    run = sub.add_parser("run", help="run the task suite (Phase 2); --dry-run lists tasks")
    run.add_argument("--dry-run", action="store_true", help="list selected tasks and exit")
    run.add_argument("--config", choices=sorted(PLANS), default=None,
                     help="run config (default: ARH_CONFIG env or 'smoke')")
    run.set_defaults(fn=_cmd_run)

    sub.add_parser("metrics", help="compute metrics from results/raw (Phase 3)").set_defaults(
        fn=_not_yet("Phase 3"))
    sub.add_parser("experiment", help="intervention experiment (Phase 5)").set_defaults(
        fn=_not_yet("Phase 5"))
    sub.add_parser("report", help="plots and tables (Phase 6)").set_defaults(
        fn=_not_yet("Phase 6"))

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
