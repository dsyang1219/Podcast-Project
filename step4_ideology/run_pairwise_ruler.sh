#!/usr/bin/env bash
# Fixed-ruler run: P1 Senate anchors as the reference set for both periods.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "[$(date -u +%FT%TZ)] compare (ruler)"; $PY step4_ideology/pairwise_scale.py compare --ruler --workers 12 --tpm 1000000 --tokens-per-call 320
echo "[$(date -u +%FT%TZ)] fit (ruler)";     $PY step4_ideology/pairwise_scale.py fit --ruler --boot 200
echo "[$(date -u +%FT%TZ)] ruler done"
