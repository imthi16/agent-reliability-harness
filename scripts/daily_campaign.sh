#!/usr/bin/env bash
# Spend one day's free-tier quota on the study, then refresh metrics and figures.
#
# Why this exists: the Gemini free tier allows 500 generate_content requests per
# day per model (quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier,
# verified against the live 429). The remaining smoke study needs ~5,700 calls,
# so it completes in roughly twelve unattended sittings rather than one.
#
# Safe to run repeatedly and safe to run on a schedule:
#   - completed episodes are skipped (episode_id resume), so nothing is re-paid
#   - a quota stop records no partial episode and exits 3, which is "come back
#     tomorrow", not a failure
#   - a lock file prevents two sittings from racing the same JSONL
#
# Install as a daily cron entry (07:00 local):
#   crontab -l 2>/dev/null | { cat; echo "0 7 * * * $PWD/scripts/daily_campaign.sh"; } | crontab -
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

  # A full day's pool is ~500 calls at ~6.5s each, so a sitting runs under an hour.
  # The 3h cap is the outermost backstop: episodes have their own wall-clock
  # deadline and each model call its own timeout, but a hang below both (a wedged
  # socket, a stuck lock) would otherwise leave this job running until tomorrow's
  # cron fires on top of it.
  timeout --signal=INT --kill-after=60s 3h uv run arh campaign --config smoke --yes
  status=$?

  case "$status" in
    0) echo "--- all selected arms complete" ;;
    3) echo "--- stopped on daily quota; resuming next run" ;;
    124|130) echo "--- HUNG: killed by the 3h cap — investigate, this should not happen" ;;
    *) echo "--- campaign exited $status (not a quota stop) — investigate" ;;
  esac

  # Refresh derived artefacts from whatever is now on disk. All of these are pure
  # recomputations over results/raw/ and spend no quota, so they are safe to run
  # even on a sitting that recorded nothing. --inject keeps the README's numbers
  # equal to metrics.json rather than to whatever was true when it was written.
  uv run arh metrics
  uv run arh report --inject README.md

  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) sitting finished (exit $status) ==="
} >>"$LOG" 2>&1

exit 0   # never fail the cron job: a quota stop is the expected daily outcome
