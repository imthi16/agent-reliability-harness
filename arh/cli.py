"""ARH command-line interface: arh audit|run|metrics|experiment|report."""

from __future__ import annotations

import argparse
import json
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
    from arh.runner.orchestrate import projection, run_campaign

    config = args.config or get_settings().arh_config
    plan = PLANS[config]
    tasks = select_tasks(config)
    out_path = Path(args.out)
    proj = projection(config, out_path)

    if args.dry_run:
        print(f"{'task_id':<20} {'bucket':>6} {'steps':>5} {'tools':>5} {'paraphrases':>11}")
        for t in tasks:
            print(f"{t.task_id:<20} {t.bucket:>6} {t.min_steps:>5} "
                  f"{len(t.tool_whitelist):>5} {len(t.paraphrases):>11}")
        print(f"\n{len(tasks)} tasks selected (config={config}; full suite = {len(load_suite())} tasks)")
        print(f"plan: K={plan.k_runs}, temperatures={list(plan.temperatures)}")

    settings = get_settings()
    agent_model, _ = settings.models()
    print(f"\nprovider={settings.arh_provider} model={agent_model} out={out_path}")
    print(f"episodes: {proj['episodes_pending']} pending "
          f"({proj['episodes_done']}/{proj['episodes_total']} already recorded)")
    print(f"projected model calls: ~{proj['est_model_calls']} canonical-path lower bound, "
          f"~{proj['est_model_calls_observed']} at the observed error rate")
    print(f"budget cap: ${settings.arh_budget_usd:.2f}")

    if args.dry_run:
        return 0
    if proj["episodes_pending"] == 0:
        print("\nnothing to do — campaign already complete.")
        return 0
    if not args.yes:
        print("\nthis run spends API quota. re-run with --yes to start.", file=sys.stderr)
        return 2

    print()
    result = run_campaign(
        config, out_path,
        max_episodes=args.max_episodes,
        on_episode=lambda r: print(
            f"  {r.task_id:<20} k{r.k_index} t{r.temperature} "
            f"{'PASS' if r.success else 'FAIL':<4} "
            f"{r.n_actions:>3}/{r.bucket:<3} {r.failure_mode or ''}"),
    )

    print(f"\ncompleted {result.completed} this run "
          f"({result.succeeded} passed), {result.remaining} remaining")
    print(f"model calls: {result.calls_made}")
    _print_attempts(result.attempts)
    _print_discards(result)
    if result.stopped_on_quota:
        print(f"({result.remaining} episodes left.)")
        return _print_quota_stop(result.quota_detail, result.quota_scope,
                                 result.key_rotations)
    if result.done:
        print("\ncampaign complete.")
    return 0


def _cmd_campaign(args) -> int:
    """Run every arm of the study in priority order until the daily quota runs out.

    Idempotent and safe to schedule: completed episodes are skipped, a quota stop
    records nothing partial, and exit 3 means "more to do tomorrow" rather than
    an error.
    """
    from arh.runner.orchestrate import ARM_NAMES, DEFAULT_ARMS, arm_status, run_all_arms

    config = args.config or get_settings().arh_config
    out_path = Path(args.out)
    settings = get_settings()
    agent_model, _ = settings.models()
    arms = tuple(a.strip() for a in args.arms.split(",")) if args.arms else None
    if arms:
        unknown = [a for a in arms if a not in ARM_NAMES]
        if unknown:
            print(f"unknown arm(s) {unknown}; choose from {ARM_NAMES}", file=sys.stderr)
            return 2

    wanted = DEFAULT_ARMS if arms is None else arms
    rows = [r for r in arm_status(config, out_path) if r["arm"] in wanted]
    print(f"provider={settings.arh_provider} model={agent_model} config={config} out={out_path}")
    # Whether rotation is armed has to be visible before the sitting, not inferred
    # afterwards from whether it happened to fire. Counts and positions only.
    from arh.agent.keys import get_rotator
    n_keys = get_rotator(settings.arh_provider).n_keys
    if n_keys > 1:
        print(f"credentials: {n_keys} key pools configured — rotates on a per-day 429, "
              f"so a sitting can spend ~{n_keys}x the daily cap")
    elif n_keys == 1:
        print("credentials: 1 key pool (set GOOGLE_API_KEY_2 to a key on a *different* "
              "project to double the daily ceiling; a same-project key buys nothing)")
    print(f"\n{'arm':<14} {'done':>9} {'pending':>8} {'est calls':>10}")
    for r in rows:
        print(f"{r['arm']:<14} {r['episodes_done']:>4}/{r['episodes_total']:<4} "
              f"{r['episodes_pending']:>8} {r['est_model_calls_observed']:>10}")
    skipped = [r["arm"] for r in arm_status(config, out_path) if r["arm"] not in wanted]
    if skipped:
        print(f"\nnot selected: {', '.join(skipped)}  (add with --arms)")
    total_pending = sum(r["episodes_pending"] for r in rows)
    total_calls = sum(r["est_model_calls_observed"] for r in rows
                      if r["episodes_pending"])
    print(f"\n{total_pending} episodes pending, ~{total_calls} model calls remaining")

    spent = rows[0]["cost_so_far_usd"] if rows else 0.0
    projected = sum(r["est_cost_usd"] or 0.0 for r in rows if r["episodes_pending"])
    have_basis = any(r["est_cost_usd"] is not None for r in rows)
    budget = settings.arh_budget_usd
    if have_basis:
        print(f"notional cost: ${spent:.2f} recorded + ~${projected:.2f} projected "
              f"= ~${spent + projected:.2f}   (budget cap ${budget:.2f})")
        print("  'notional' = published standard-tier token prices. Free-tier requests "
              "are not billed, so actual spend is $0 while the quota lasts.")
        if spent + projected > budget:
            # CLAUDE.md: print the projection and abort anything that projects past
            # the cap. Said up front rather than discovered two-thirds through.
            print(f"\nWARNING: the projection exceeds ARH_BUDGET_USD (${budget:.2f}). "
                  f"The campaign will stop at the cap with work remaining.\n"
                  f"         Raise it (ARH_BUDGET_USD=10) to complete the study, or "
                  f"accept the halt.", file=sys.stderr)
    else:
        print(f"notional cost: no recorded episodes yet, so no projection basis "
              f"(budget cap ${budget:.2f})")

    if args.dry_run:
        return 0
    if total_pending == 0:
        print("\nnothing to do — every selected arm is complete.")
        return 0
    if not args.yes:
        print("\nthis run spends API quota. re-run with --yes to start.", file=sys.stderr)
        return 2

    from arh.runner.orchestrate import CampaignLocked

    print()
    try:
        totals = _run_arms(config, out_path, arms, args)
    except CampaignLocked as exc:
        # Expected under a periodic schedule: a long sitting can still be running
        # when the next probe fires. A distinct exit code keeps it out of the
        # "investigate this" bucket in the cron log.
        print(f"\nanother sitting already owns {out_path}: {exc}", file=sys.stderr)
        return 4

    print(f"completed {totals['completed']} episodes this sitting "
          f"({totals['succeeded']} passed), {totals['remaining']} remaining overall")
    print(f"model calls: {totals['calls_made']}")
    _print_attempts(totals.get("attempts", {}))
    if totals.get("key_rotations"):
        print(f"key rotations: {totals['key_rotations']} "
              f"(a drained per-day pool was swapped for the next key's)")
    if totals["discarded"]:
        print(f"\nWARNING: {totals['discarded']} episode(s) discarded as harness "
              f"failures, not scored. Investigate.", file=sys.stderr)
    if totals["timeouts"]:
        print(f"\nWARNING: {totals['timeouts']} episode(s) hit the wall-clock budget "
              f"and were scored as failures. The budget carries ~3x margin over "
              f"measured latency, so these warrant a look — a slow provider and a "
              f"floundering agent look identical here:", file=sys.stderr)
        for line in totals["timeout_episodes"][:10]:
            print(f"  {line}", file=sys.stderr)
    if totals["stopped_on_quota"]:
        return _print_quota_stop(totals.get("quota_detail"), totals.get("quota_scope"),
                                 totals.get("key_rotations", 0))
    if totals["stopped_on_budget"]:
        print(f"\nSTOPPED: notional cost reached the ARH_BUDGET_USD cap "
              f"(${get_settings().arh_budget_usd:.2f}) with {totals['remaining']} "
              f"episodes remaining.")
        print("Nothing was actually billed if you are on the free tier — the cap "
              "counts published token prices. Raise ARH_BUDGET_USD to continue.")
        return 5
    if totals["remaining"] == 0:
        print("\nall selected arms complete. Next: `arh metrics` then `arh report`.")
    return 0


def _run_arms(config, out_path, arms, args) -> dict:
    from arh.runner.orchestrate import run_all_arms

    return run_all_arms(
        config, out_path, arms=arms,
        use_verifier_model=args.use_verifier_model,
        on_episode=lambda r: print(
            f"  {r.task_id:<20} k{r.k_index} {r.perturbation:<6} "
            f"{'iv' if r.intervention else 'base':<4} "
            f"{'PASS' if r.success else 'FAIL':<4} {r.n_actions:>3}/{r.bucket:<3} "
            f"rb={r.n_rollbacks} {r.failure_mode or ''}"),
        on_arm=lambda name, res: print(
            f"  -- arm '{name}': {res.completed} done this sitting, "
            f"{res.remaining} left\n"),
    )


def _print_discards(result) -> None:
    """Harness-caused drops are never silent — see CampaignResult.discarded."""
    if not result.discarded:
        return
    print(f"\nWARNING: {result.discarded} episode(s) discarded as harness failures, "
          f"not scored. Investigate before trusting this arm:", file=sys.stderr)
    for reason in result.discard_reasons[:10]:
        print(f"  {reason}", file=sys.stderr)


def _fmt_duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m{int(seconds % 60):02d}s"


def _print_attempts(attempts: dict) -> None:
    """The sitting's ledger of attempts that produced no episode.

    Printed unconditionally when any exist, and as a ledger rather than a warning:
    a quota stop always discards exactly one attempt, so alarming on the presence
    of any would cry wolf every single sitting. Wall clock is what distinguishes
    routine from pathological, so it leads — this exists because a sitting lost
    2h13m with nothing on disk naming where it went.
    """
    if not attempts:
        return
    total = sum(t.count for t in attempts.values())
    wall = sum(t.wall_s for t in attempts.values())
    calls = sum(t.calls for t in attempts.values())
    print(f"\nattempts that produced no episode: {total} across "
          f"{len(attempts)} work item(s) — {_fmt_duration(wall)} of wall clock, "
          f"{calls} model calls (not written, so invisible on disk)")
    worst = sorted(attempts.items(), key=lambda kv: -kv[1].wall_s)
    for episode_id, tally in worst[:5]:
        print(f"  {episode_id:<28} x{tally.count} {_fmt_duration(tally.wall_s):>7} "
              f"{tally.calls:>4} calls  {'; '.join(tally.causes[:3])}")
    if len(worst) > 5:
        print(f"  ... and {len(worst) - 5} more work item(s)")


# Which pool the 429 named, phrased so the log never claims more than the provider
# said. See orchestrate.quota_scope for why "unspecified" is a legitimate answer.
_QUOTA_LABELS = {
    "per_day": "daily provider quota exhausted",
    "per_minute": "PER-MINUTE rate limit hit, not the daily pool",
    "unspecified": "provider quota exhausted (pool unspecified by the 429)",
}


def _print_quota_stop(detail: str | None, scope: str | None, rotations: int = 0) -> int:
    """Report a quota stop with the 429 that caused it. Returns the exit code.

    Shared by every command that can stop on quota, because the interesting case is
    the one a single-arm run is *most* likely to hit: a per-minute stop reads exactly
    like the routine daily one, and reporting it as "resume tomorrow" would send the
    operator away for 24h from a fault that a config change fixes in a minute.
    """
    scope = scope or "unspecified"
    print(f"\nSTOPPED: {_QUOTA_LABELS[scope]}. No partial episode was recorded.")
    if rotations:
        # Otherwise a two-pool sitting and a one-pool sitting print the same thing,
        # and "quota exhausted" would read as 500 spent when it was 1000.
        print(f"  {rotations + 1} credential pool(s) drained this sitting "
              f"(rotated {rotations}x).")
    if detail:
        print(f"  provider said: {detail[:600]}")
    if scope == "per_minute":
        print("  This is NOT the daily reset. REQUESTS_PER_SECOND in config.py is too "
              "high for the observed per-minute ceiling, and re-running will stop the "
              "same way with the day's pool still unspent.", file=sys.stderr)
        return 6
    print("Re-run this same command later; it re-spends nothing.")
    return 3


def _cmd_experiment(args) -> int:
    """Run the intervention arm, then write the paired before/after comparison.

    Reads the control arm from the same JSONL the baseline campaign wrote, so a
    comparison can only ever be made against episodes that actually exist. With
    `--compare-only` nothing is spent: the table is recomputed from disk.
    """
    from arh.metrics.aggregate import compare_arms
    from arh.runner.orchestrate import projection, run_campaign
    from arh.runner.record import read_records

    config = args.config or get_settings().arh_config
    out_path, report_path = Path(args.out), Path(args.report)
    settings = get_settings()

    if not args.compare_only:
        proj = projection(config, out_path, intervention=True)
        agent_model, verifier_model = settings.models()
        print(f"provider={settings.arh_provider} agent={agent_model} out={out_path}")
        print(f"verifier: deterministic checks only"
              if not args.use_verifier_model else f"verifier: {verifier_model} (rubric enabled)")
        print(f"intervention episodes: {proj['episodes_pending']} pending "
              f"({proj['episodes_done']}/{proj['episodes_total']} already recorded)")
        print(f"projected model calls: ~{proj['est_model_calls']} canonical-path lower bound, "
              f"~{proj['est_model_calls_observed']} at the observed error rate "
              f"(rollback retries add more)")
        print(f"budget cap: ${settings.arh_budget_usd:.2f}")

        if args.dry_run:
            return 0
        if proj["episodes_pending"] and not args.yes:
            print("\nthis run spends API quota. re-run with --yes to start.", file=sys.stderr)
            return 2

        if proj["episodes_pending"]:
            print()
            result = run_campaign(
                config, out_path,
                max_episodes=args.max_episodes,
                intervention=True,
                use_verifier_model=args.use_verifier_model,
                on_episode=lambda r: print(
                    f"  {r.task_id:<20} k{r.k_index} "
                    f"{'PASS' if r.success else 'FAIL':<4} "
                    f"{r.n_actions:>3}/{r.bucket:<3} "
                    f"rb={r.n_rollbacks} {r.failure_mode or ''}"),
            )
            print(f"\ncompleted {result.completed} this run "
                  f"({result.succeeded} passed), {result.remaining} remaining")
            _print_attempts(result.attempts)
            _print_discards(result)
            if result.stopped_on_quota:
                print(f"({result.remaining} episodes left.)")
                _print_quota_stop(result.quota_detail, result.quota_scope,
                                  result.key_rotations)

    if not out_path.exists():
        print(f"no episodes at {out_path}", file=sys.stderr)
        return 2

    comparison = compare_arms(read_records(out_path))
    if comparison is None:
        print("\nno intervention episodes recorded yet — nothing to compare.", file=sys.stderr)
        return 2

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    _print_comparison(comparison)
    print(f"\nwrote {report_path}")
    return 0


def _print_comparison(c: dict) -> None:
    before, after, delta = c["control"], c["intervention"], c["delta"]
    print(f"\npaired cells: {c['n_paired_cells']} "
          f"(excluded unpaired: {c['unpaired_episodes_excluded']})")
    print(f"\n{'metric':<22} {'control':>10} {'intervention':>13} {'delta':>10}")
    rows = [
        ("pass^1", before["pass_1"], after["pass_1"], delta["pass_1_points"], "pts"),
        (f"pass^{before['k_max']}", before["pass_k_max"], after["pass_k_max"],
         delta["pass_k_max_points"], "pts"),
        ("accuracy", before["accuracy"], after["accuracy"], delta["accuracy_points"], "pts"),
        ("p_hat", before["p_hat"], after["p_hat"], delta["p_hat"], ""),
        ("H50 (steps)", before["h50"], after["h50"], delta["h50"], ""),
        ("R_Con", before["R_Con"], after["R_Con"], delta["R_Con"], ""),
        ("R_Pred", before["R_Pred"], after["R_Pred"], delta["R_Pred"], ""),
    ]
    for name, b, a, d, unit in rows:
        suffix = f" {unit}" if unit and d is not None else ""
        print(f"{name:<22} {_fmt(b):>10} {_fmt(a):>13} "
              f"{('null' if d is None else format(d, '+.3f')) + suffix:>10}")
    print(f"\ncost: {_fmt(before['mean_total_tokens'])} -> "
          f"{_fmt(after['mean_total_tokens'])} mean tokens/episode "
          f"({'null' if delta['cost_multiple_tokens'] is None else format(delta['cost_multiple_tokens'], '.2f')}x)")
    print(f"rollbacks: {_fmt(after['mean_rollbacks'])} per intervention episode; "
          f"verifier model calls: {after['verifier_model_calls']}")
    print(f"failure modes  control: {before['failure_modes'] or '{}'}")
    print(f"failure modes      int: {after['failure_modes'] or '{}'}")
    if not c["k_max_comparable"]:
        print("\nWARNING: arms have different K; pass^K values are not comparable.")
    for warning in c.get("warnings") or []:
        print(f"\nWARNING: {warning}", file=sys.stderr)


def _cmd_metrics(args) -> int:
    from arh.metrics.aggregate import metrics_from

    source, out = Path(args.source), Path(args.out)
    if not source.exists():
        print(f"no episodes at {source}", file=sys.stderr)
        return 2

    m = metrics_from(source, out)
    if not m.get("n_episodes"):
        print(f"no episodes found in {source}", file=sys.stderr)
        return 2

    head = m["headline"]
    print(f"episodes: {m['n_episodes']} ({m['n_baseline_episodes']} baseline)")
    print(f"pass^1 = {_fmt(head['pass_1'])}  ->  "
          f"pass^{head['k_max']} = {_fmt(head['pass_k_max'])}"
          + (f"  ({head['delta_points']:.1f} pts)" if head["delta_points"] is not None else ""))
    print(f"p_hat  = {_fmt(head['p_hat'])}   H50 = "
          f"{'n/a' if head['h50'] is None else format(head['h50'], '.1f')} steps")
    print(f"R_Con = {_fmt(m['dimensions']['R_Con'])}  "
          f"R_Pred = {_fmt(m['dimensions']['R_Pred'])}  "
          f"R_Rob = {_fmt(m['dimensions']['R_Rob'])}  ->  R = {_fmt(m['R'])}")
    for reason in m["incomplete"]:
        print(f"  incomplete: {reason}")
    print(f"\nwrote {out}")
    return 0


def _cmd_report(args) -> int:
    """Render figures and markdown tables from metrics.json. Spends nothing.

    Reads metrics.json rather than raw episodes on purpose: the report can only
    show numbers that `arh metrics` has already committed to a file, so a figure
    can never disagree with the recorded metric.
    """
    from arh.report import plots, tables

    metrics_path, out_dir = Path(args.metrics), Path(args.out_dir)
    if not metrics_path.exists():
        print(f"no metrics at {metrics_path} — run `arh metrics` first", file=sys.stderr)
        return 2

    metrics = json.loads(metrics_path.read_text())
    if not metrics.get("n_episodes"):
        print(f"{metrics_path} has no episodes; nothing to report", file=sys.stderr)
        return 2

    figures = plots.render_all(metrics, out_dir / "plots")
    for name, path in figures.items():
        print(f"  {'wrote' if path else 'skipped':<8} {name:<20} "
              f"{path if path else '(no data for this figure)'}")

    markdown = tables.render_all(metrics)
    md_path = out_dir / "report.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown)
    print(f"\nwrote {md_path}")

    if args.inject:
        target = Path(args.inject)
        if not target.exists():
            print(f"no such file to inject into: {target}", file=sys.stderr)
            return 2
        try:
            changed = tables.inject_into_file(metrics, target)
        except tables.MarkersMissing as exc:
            print(f"{target}: {exc}", file=sys.stderr)
            return 2
        print(f"{'updated' if changed else 'unchanged'} {target} (generated block)")

    if args.print_tables:
        print()
        print(markdown)
    return 0


def _fmt(value) -> str:
    return "null" if value is None else f"{value:.3f}"


def _not_yet(phase: str):
    def cmd(_args) -> int:
        print(f"not implemented yet — arrives in {phase}.", file=sys.stderr)
        return 2

    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arh", description="Agent Reliability Harness")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("audit", help="summarize suite and result artifacts").set_defaults(fn=_cmd_audit)

    run = sub.add_parser("run", help="run (or resume) a campaign; --dry-run to inspect")
    run.add_argument("--dry-run", action="store_true", help="list selected tasks and exit")
    run.add_argument("--config", choices=sorted(PLANS), default=None,
                     help="run config (default: ARH_CONFIG env or 'smoke')")
    run.add_argument("--out", default="results/raw/episodes.jsonl",
                     help="JSONL sink; existing episode_ids in it are skipped on resume")
    run.add_argument("--max-episodes", type=int, default=None,
                     help="cap this sitting; the rest resume on the next run")
    run.add_argument("--yes", action="store_true", help="authorise spending API quota")
    run.set_defaults(fn=_cmd_run)

    metrics = sub.add_parser("metrics", help="recompute metrics.json from raw episodes")
    metrics.add_argument("--from", dest="source", default="results/raw",
                         help="episode JSONL file or directory")
    metrics.add_argument("--out", default="results/metrics.json")
    metrics.set_defaults(fn=_cmd_metrics)
    camp = sub.add_parser("campaign",
                          help="run every arm in priority order until quota runs out "
                               "(idempotent; safe to schedule daily)")
    camp.add_argument("--config", choices=sorted(PLANS), default=None)
    camp.add_argument("--out", default="results/raw/episodes.jsonl")
    camp.add_argument("--arms", default=None,
                      help="comma-separated subset, e.g. 'baseline,intervention' "
                           "(default: all, in priority order)")
    camp.add_argument("--dry-run", action="store_true", help="show per-arm status and exit")
    camp.add_argument("--use-verifier-model", action="store_true",
                      help="intervention arm: enable the judgment-based rubric")
    camp.add_argument("--yes", action="store_true", help="authorise spending API quota")
    camp.set_defaults(fn=_cmd_campaign)

    exp = sub.add_parser("experiment",
                         help="run the intervention arm and compare it to the control")
    exp.add_argument("--config", choices=sorted(PLANS), default=None)
    exp.add_argument("--out", default="results/raw/episodes.jsonl",
                     help="same JSONL as the baseline campaign; the control arm is read from it")
    exp.add_argument("--report", default="results/experiment.json")
    exp.add_argument("--max-episodes", type=int, default=None)
    exp.add_argument("--dry-run", action="store_true")
    exp.add_argument("--compare-only", action="store_true",
                     help="recompute the before/after table from disk, spending nothing")
    exp.add_argument("--use-verifier-model", action="store_true",
                     help="enable the judgment-based rubric (one VERIFIER_MODEL call per step)")
    exp.add_argument("--yes", action="store_true", help="authorise spending API quota")
    exp.set_defaults(fn=_cmd_experiment)

    report = sub.add_parser("report", help="render figures and markdown tables (spends nothing)")
    report.add_argument("--metrics", default="results/metrics.json")
    report.add_argument("--out-dir", default="results")
    report.add_argument("--print-tables", action="store_true",
                        help="also print the markdown to stdout")
    report.add_argument("--inject", default=None, metavar="FILE",
                        help="refresh the ARH:BEGIN/ARH:END block in FILE (e.g. README.md) "
                             "so its numbers cannot drift from metrics.json")
    report.set_defaults(fn=_cmd_report)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
