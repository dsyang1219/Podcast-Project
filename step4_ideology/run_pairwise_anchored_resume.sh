#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "[$(date -u +%FT%TZ)] compare (anchored, resumed, fast)"; $PY step4_ideology/pairwise_scale.py compare --anchored --workers 12 --tpm 1000000 --tokens-per-call 320
echo "[$(date -u +%FT%TZ)] fit (anchored)";       $PY step4_ideology/pairwise_scale.py fit --anchored --boot 200
echo "[$(date -u +%FT%TZ)] anchored done"
