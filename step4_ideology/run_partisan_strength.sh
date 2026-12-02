#!/bin/bash
# Partisan-strength benchmark (frontier model) and cheaper scalers on the stratified sandbox sample.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
echo "[$(date -u +%FT%TZ)] frontier gpt-5.5"
$PY step4_ideology/partisan_strength.py label --model gpt-5.5-2026-04-23 --tag frontier --workers 8 --tpm 400000 --tokens-per-call 1100
echo "[$(date -u +%FT%TZ)] frontier2 gpt-5.4 (300)"
$PY step4_ideology/partisan_strength.py label --model gpt-5.4-2026-03-05 --tag frontier2 --n 300 --workers 8 --tpm 400000 --tokens-per-call 1100
echo "[$(date -u +%FT%TZ)] mini"
$PY step4_ideology/partisan_strength.py label --model gpt-5.4-mini-2026-03-17 --tag mini --workers 12 --tpm 1000000 --tokens-per-call 1100
echo "[$(date -u +%FT%TZ)] nano"
$PY step4_ideology/partisan_strength.py label --model gpt-5.4-nano-2026-03-17 --tag nano --workers 12 --tpm 1000000 --tokens-per-call 1100
echo "[$(date -u +%FT%TZ)] embed"
$PY step4_ideology/partisan_strength.py embed
echo "[$(date -u +%FT%TZ)] report"
$PY step4_ideology/partisan_strength.py report > /dev/null
echo "[$(date -u +%FT%TZ)] partisan strength done"
