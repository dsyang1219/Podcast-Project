#!/bin/bash
# External check of the partisan-strength codebook on Ballard et al. (2023) hand-coded tweets; waits for the main chain.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
until grep -q "partisan strength done" step4_ideology/logs/partisan_strength.log; do sleep 60; done
G="Tweet by a member of Congress"
echo "[$(date -u +%FT%TZ)] ballard mini"
$PY step4_ideology/partisan_strength.py label --sample sample_ballard.csv --genre "$G" --model gpt-5.4-mini-2026-03-17 --tag ballard_mini --workers 12 --tpm 1000000 --tokens-per-call 900
echo "[$(date -u +%FT%TZ)] ballard frontier (400)"
$PY step4_ideology/partisan_strength.py label --sample sample_ballard.csv --genre "$G" --model gpt-5.5-2026-04-23 --tag ballard_frontier --n 400 --workers 8 --tpm 400000 --tokens-per-call 900
echo "[$(date -u +%FT%TZ)] external report"
$PY step4_ideology/partisan_strength.py external_report > /dev/null
echo "[$(date -u +%FT%TZ)] external done"
