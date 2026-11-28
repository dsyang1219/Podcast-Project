#!/usr/bin/env bash
# Anchored pairwise scaling on the sandbox: waits for senate_anchors.py to finish
# (anchors.csv), then breakdown -> compare -> fit with --anchored.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while pgrep -f "^[^ ]*python[^ ]* step4_ideology/senate_anchors[.]py" > /dev/null; do sleep 30; done
if [ ! -s data/output/pairwise/anchors.csv ]; then echo "[$(date -u +%FT%TZ)] Error: anchors.csv missing"; exit 1; fi
echo "[$(date -u +%FT%TZ)] breakdown (anchored)"; $PY step4_ideology/pairwise_scale.py breakdown --anchored --workers 4
echo "[$(date -u +%FT%TZ)] compare (anchored)";   $PY step4_ideology/pairwise_scale.py compare --anchored --workers 4
echo "[$(date -u +%FT%TZ)] fit (anchored)";       $PY step4_ideology/pairwise_scale.py fit --anchored --boot 200
echo "[$(date -u +%FT%TZ)] anchored done"
