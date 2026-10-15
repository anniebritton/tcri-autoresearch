#!/bin/sh
# Scheduled entry point for `tcri capture`, run by launchd (see
# agu-26/data/capture2026/README.md). Appends to a log and raises a macOS
# notification when the capture or its verification exits non-zero.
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
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) capture exit $status"
} >>"$LOG" 2>&1
if [ "${status:-1}" -ne 0 ]; then
  osascript -e "display notification \"tcri capture failed; see $LOG\" with title \"TCRI capture\"" >/dev/null 2>&1
fi
exit "${status:-1}"
