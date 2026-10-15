#!/bin/sh
# Scheduled entry point for `tcri capture`, run by launchd (see
# agu-26/data/capture2026/README.md). Appends to a durable log and exits non-zero
# when the capture or its verification fails; the log is the alert record.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$HOME/Library/Logs/tcri-capture"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/capture.log"
cd "$REPO" || exit 1
{
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) capture start"
  uv run python -m tcri.cli capture && uv run python -m tcri.cli capture --verify
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "=== FAILED: exit $status"
  fi
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) capture exit $status"
} >>"$LOG" 2>&1
exit "${status:-1}"
