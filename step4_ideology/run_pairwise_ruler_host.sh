#!/usr/bin/env bash
# Host-only variant of the fixed-ruler run (passages from the sandbox speaker layer).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
V="--variant host"
echo "[$(date -u +%FT%TZ)] breakdown (host, ruler)"; $PY step4_ideology/pairwise_scale.py breakdown $V --ruler --workers 12 --tpm 1000000 --tokens-per-call 560
echo "[$(date -u +%FT%TZ)] compare (host, ruler)";   $PY step4_ideology/pairwise_scale.py compare $V --ruler --workers 12 --tpm 1000000 --tokens-per-call 320
echo "[$(date -u +%FT%TZ)] fit (host, ruler)";       $PY step4_ideology/pairwise_scale.py fit $V --ruler --boot 200
echo "[$(date -u +%FT%TZ)] host ruler done"
