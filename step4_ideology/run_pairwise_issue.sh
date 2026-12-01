#!/bin/bash
# Within-issue pairwise design on the sandbox: CAP domain coding -> same-domain comparisons -> fit.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
echo "[$(date -u +%FT%TZ)] code"
$PY step4_ideology/pairwise_issue.py code --workers 12 --tpm 1000000 --tokens-per-call 400
echo "[$(date -u +%FT%TZ)] compare"
$PY step4_ideology/pairwise_issue.py compare --workers 12 --tpm 1000000 --tokens-per-call 320
echo "[$(date -u +%FT%TZ)] fit"
$PY step4_ideology/pairwise_issue.py fit --boot 200
echo "[$(date -u +%FT%TZ)] issue run done"
