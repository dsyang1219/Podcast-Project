#!/usr/bin/env bash
# Run a command and append start time, wall seconds, exit code and the command to data/output/rebuild/command_log.tsv.
cd "$(dirname "$0")/../.."
LOG=data/output/rebuild/command_log.tsv
[ -f "$LOG" ] || printf 'start_utc\tseconds\trc\tcommand\n' > "$LOG"
t0=$(date +%s); s=$(date -u +%FT%TZ)
"$@"; rc=$?
printf '%s\t%s\t%s\t%s\n' "$s" "$(( $(date +%s) - t0 ))" "$rc" "$*" >> "$LOG"
exit $rc
