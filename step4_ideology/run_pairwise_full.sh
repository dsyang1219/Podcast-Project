#!/bin/bash
# Full-corpus yearly pairwise scale: extraction -> CAP coding -> within-issue comparisons with the fixed ruler -> fit.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
echo "[$(date -u +%FT%TZ)] breakdown"
$PY step4_ideology/pairwise_full.py breakdown --workers ${WORKERS:-32} --tpm 1800000 --tokens-per-call 560
echo "[$(date -u +%FT%TZ)] code"
$PY step4_ideology/pairwise_full.py code --workers ${WORKERS:-32} --tpm 1800000 --tokens-per-call 400
echo "[$(date -u +%FT%TZ)] compare"
$PY step4_ideology/pairwise_full.py compare --workers ${WORKERS:-32} --tpm 1800000 --tokens-per-call 320
echo "[$(date -u +%FT%TZ)] fit"
$PY step4_ideology/pairwise_full.py fit --boot 200 > /dev/null
echo "[$(date -u +%FT%TZ)] full run done"
