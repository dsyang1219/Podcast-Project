#!/usr/bin/env bash
# Thermostat for the December 2026 rebuild's GPU jobs (added 28 Dec at the user's request to run the box cooler).
# Every POLL seconds it reads the die temperature; at or above HIGH_C it SIGSTOPs every matching job, at or below
# LOW_C it SIGCONTs them. Jobs are matched by command line: the Qwen judge (addressee.py label) and the MFTE taggers
# of the rebuild (python -m MFTE --path data/output/rebuild/). Stopped processes keep their GPU memory and resume
# exactly where they were; the supervisor's own checks (kill -0, counts_raw.csv) are unaffected.
#
#   HIGH_C=65 LOW_C=58 setsid nohup bash step6_register/rebuild/gpu_thermostat.sh > data/output/rebuild/thermostat.log 2>&1 &
set -uo pipefail
HIGH_C="${HIGH_C:-65}"; LOW_C="${LOW_C:-58}"; POLL="${POLL:-10}"
ts() { date -u +%FT%TZ; }
jobs_() { ps -eo pid,stat,cmd | awk '($3 ~ /python/ && (($0 ~ /addressee\.py label/) || ($0 ~ /code_reviews_local\.py/) || ($0 ~ /-m MFTE --path data\/output\/rebuild\//))) {print $1" "$2}'; }
state=run; paused_s=0; t_last=$SECONDS
echo "[$(ts)] thermostat up: pause at >= ${HIGH_C}C, resume at <= ${LOW_C}C, poll ${POLL}s"
while :; do
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -n "$t" ]; then
    if [ "$state" = run ] && [ "$t" -ge "$HIGH_C" ]; then
      pids=$(jobs_ | awk '$2 !~ /^T/ {print $1}')
      if [ -n "$pids" ]; then kill -STOP $pids; state=paused; t_last=$SECONDS; echo "[$(ts)] ${t}C: paused $(echo $pids | wc -w) job(s): $(echo $pids | tr '\n' ' ')"; fi
    elif [ "$state" = paused ] && [ "$t" -le "$LOW_C" ]; then
      pids=$(jobs_ | awk '$2 ~ /^T/ {print $1}')
      [ -n "$pids" ] && kill -CONT $pids
      paused_s=$((paused_s + SECONDS - t_last)); state=run; echo "[$(ts)] ${t}C: resumed $(echo $pids | wc -w) job(s); paused so far $((paused_s/60)) min"
    fi
  fi
  # a job started while paused (e.g. a freshly launched tagger) is left running: the gate already held it below GATE_C
  sleep "$POLL"
done
