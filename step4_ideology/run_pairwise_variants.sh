#!/bin/bash
# Judge-model and prompt-wording robustness of the pairwise scale (P2 pilot matchups re-judged).
# haiku (Anthropic) is skipped: the ANTHROPIC_API_KEY in .env is rejected (401).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
for v in nano left terse raw; do
  echo "[$(date -u +%FT%TZ)] variant $v"
  $PY step4_ideology/pairwise_variants.py compare --variant $v --workers 12 --tpm 1000000 --tokens-per-call 320
done
echo "[$(date -u +%FT%TZ)] variant gpt54"
$PY step4_ideology/pairwise_variants.py compare --variant gpt54 --workers 8 --tpm 400000 --tokens-per-call 320
echo "[$(date -u +%FT%TZ)] fit"
$PY step4_ideology/pairwise_variants.py fit --boot 100
echo "[$(date -u +%FT%TZ)] variants done"
