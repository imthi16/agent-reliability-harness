#!/usr/bin/env bash
# Spend the day's free-tier quota on the study, then refresh metrics and figures.
#
# Why this exists: the Gemini free tier allows 500 generate_content requests per
# day per model (quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier,
# verified against the live 429). The remaining smoke study needs ~5,700 calls,
# so it completes in roughly twelve unattended sittings rather than one.
#
# **Run this every few hours, not once a day.** The daily pool resets at midnight
# Pacific, which is 07:00 UTC in summer and 08:00 UTC in winter — an hour that
# moves with US daylight saving and is nowhere near local midnight here
# (Asia/Kolkata, UTC+5:30). A once-daily entry at 07:00 local fires at 01:30 UTC,
# i.e. 5.5h *before* the reset, so it lands in the previous window that the last
# sitting already drained: exit 3, no work, every day, forever. Probing every 4h
# is immune to the exact reset hour and to DST, and costs nothing when exhausted
# because a 429 does not consume quota.
#
# Safe to run repeatedly and safe to run on a schedule:
#   - completed episodes are skipped (episode_id resume), so nothing is re-paid
#   - a quota stop records no partial episode and exits 3, which is "come back
#     later", not a failure
#   - a lock file prevents two sittings racing the same JSONL; the second exits 4
#   - and it refuses to recompute or commit while ANY sitting owns that JSONL,
#     including a manual one this script never contended with (see below)
#
# Install (every 4 hours). Note the quotes: this path contains a space, and cron
# hands the line to `sh -c`, which would otherwise split it.
#   crontab -l 2>/dev/null | { cat; echo "0 */4 * * * \"$PWD/scripts/daily_campaign.sh\""; } | crontab -
# Remove it again with `crontab -e`.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

LOG_DIR="$REPO/results/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/campaign-$(date -u +%Y-%m-%d).log"

# cron gives a minimal PATH; uv is usually installed under ~/.local/bin.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

{
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) starting sitting ==="

  # A full day's pool is ~500 calls at ~6.5s each, so one pool runs under an hour.
  # The cap is the outermost backstop: episodes have their own wall-clock deadline
  # and each model call its own timeout, but a hang below both (a wedged socket, a
  # stuck lock) would otherwise leave this job running until the next cron fires on
  # top of it.
  #
  # It scales with the number of configured pools because key rotation means one
  # sitting now spends a pool *per key*. A fixed 3h would SIGINT a perfectly healthy
  # three-key sitting partway through and log it as HUNG — a false alarm that also
  # throws away the rest of the day's quota. 90m/pool is ~65% headroom over the
  # measured ~54m; the 3h floor keeps the single-key case exactly as it was.
  # `--dry-run` spends nothing and reads the count from keys.discover(), so this
  # cannot drift from what the campaign actually rotates through.
  pools=$(uv run arh campaign --dry-run 2>/dev/null |
            sed -n 's/^credentials: \([0-9]\{1,\}\) key pool.*/\1/p')
  [ -z "$pools" ] && pools=1
  cap=$(( pools * 90 ))
  [ "$cap" -lt 180 ] && cap=180
  echo "--- ${pools} key pool(s) configured; watchdog cap ${cap}m"

  timeout --signal=INT --kill-after=60s "${cap}m" uv run arh campaign --config smoke --yes
  status=$?

  case "$status" in
    0) echo "--- all selected arms complete" ;;
    3) echo "--- stopped on quota; resuming next run (the campaign logged which pool" \
            "and the 429 that said so — do not infer 'daily' from this line alone)" ;;
    4) echo "--- another sitting holds the lock; nothing to do this run" ;;
    # A per-minute stop is not the daily reset, so "resume next run" is wrong advice:
    # the pool is still full and the next probe reproduces the same stop. Four hours
    # of that reads as ordinary quota-bound progress in the log while the day's 500
    # goes unspent, which is why this gets its own status rather than folding into 3.
    6) echo "--- PACING FAULT: hit the per-minute rate limit, not the daily pool." \
            "The day's quota is likely still available. Lower REQUESTS_PER_SECOND" \
            "in arh/config.py; re-running unchanged will stop the same way." ;;
    124|130) echo "--- HUNG: killed by the ${cap}m cap — investigate, this should not happen" ;;
    *) echo "--- campaign exited $status (not a quota stop) — investigate" ;;
  esac

  # Is anyone still writing episodes? If so, everything below would publish a
  # mid-flight snapshot, so none of it runs.
  #
  # This is NOT covered by the exit-4 branch above, which was the assumption that
  # let it happen. On 2026-09-08 a manual `arh campaign --arms struct` sitting was
  # collecting while this job fired. `struct` is not in DEFAULT_ARMS, so *this*
  # script's campaign found nothing pending, never contended for the lock, and
  # exited 0 -- then recomputed and committed 88f9270 with R_struct measured on 41
  # of 48 episodes. A partial arm published as a finished measurement.
  #
  # So the guard is the lock itself, not this run's exit status. The PID is checked
  # for liveness because a watchdog-killed sitting (124/130 above) leaves the lock
  # behind, and refusing to publish forever afterwards would be its own failure.
  LOCK="$REPO/results/raw/episodes.jsonl.lock"
  holder=""
  if [ -f "$LOCK" ]; then
    pid="$(cat "$LOCK" 2>/dev/null)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      holder="$pid"
    else
      echo "--- stale lock (PID ${pid:-unset} is gone); proceeding with the refresh"
    fi
  fi

  if [ -n "$holder" ]; then
    echo "--- SKIPPING metrics, report and commit: PID $holder still owns"
    echo "    results/raw/episodes.jsonl. Any snapshot now would be mid-flight."
    echo "    Whoever finishes that sitting refreshes the evidence pack."
  else

  # Refresh derived artefacts from whatever is now on disk. All of these are pure
  # recomputations over results/raw/ and spend no quota, so they are safe to run
  # even on a sitting that recorded nothing. --inject keeps the README's numbers
  # equal to metrics.json rather than to whatever was true when it was written.
  uv run arh metrics
  uv run arh report --inject README.md

  # Commit the evidence pack, but ONLY when new episodes actually landed.
  #
  # Gated on episodes.jsonl rather than on "anything changed": metrics.json carries
  # a fresh `generated_at` on every recompute, so an "any diff" gate would commit a
  # timestamp every four hours and bury the real data commits in noise.
  #
  # Tests run first. An unattended commit of a state whose suite is red would
  # record numbers produced by code known to be broken, which is worse than
  # leaving them uncommitted for a human to look at.
  if ! git diff --quiet -- results/raw/episodes.jsonl 2>/dev/null; then
    n_ep=$(grep -c . results/raw/episodes.jsonl 2>/dev/null || echo '?')
    if uv run pytest -q >/dev/null 2>&1; then
      git add results README.md
      git commit -q -m "data: campaign sitting — ${n_ep} episodes recorded

Automated by scripts/daily_campaign.sh. Evidence pack recomputed from
results/raw/ by \`arh metrics\` and \`arh report\`; no number is hand-entered.
Full test suite passed before this commit." \
        && echo "--- committed evidence pack (${n_ep} episodes)"
    else
      echo "--- NOT COMMITTED: test suite is failing. New episodes are on disk but"
      echo "    the code that scored them is broken — investigate before trusting them."
    fi
  else
    echo "--- no new episodes; nothing to commit"
  fi

  fi   # end of the "nobody owns the JSONL" guard

  # Completion banner, so finishing is visible without reading the whole log.
  if uv run arh campaign --dry-run 2>/dev/null | grep -q "^0 episodes pending"; then
    echo "=== STUDY COMPLETE: every selected arm has finished. ==="
    echo "    Read results/report.md and the README headline; then EXPERIMENT.md §6"
    echo "    is the section still waiting on a human to write up."
  fi

  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) sitting finished (exit $status) ==="
} >>"$LOG" 2>&1

exit 0   # never fail the cron job: a quota stop is the expected daily outcome
