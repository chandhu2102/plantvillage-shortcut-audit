#!/usr/bin/env bash
# Wait for an in-flight run_all.sh to finish, then run more configs.
#
# This lives in a file rather than being passed to `bash -c` on purpose. An
# inline `bash -c 'while pgrep -f "run_all.sh" ...'` matches *itself* — the
# pattern appears in its own command line — so the wait loop never exits and
# the queued work silently never starts.
#
# Usage:
#   nohup scripts/queue_after.sh exp1_naive_random >> results/run_all.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/.."

while pgrep -f "run_all\.sh" >/dev/null 2>&1; do
  sleep 60
done

exec scripts/run_all.sh "$@"
