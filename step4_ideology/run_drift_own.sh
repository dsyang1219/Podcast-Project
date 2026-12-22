#!/bin/bash
# Full-pipeline drift: each OpenAI judge redoes the extraction step, then judges the same pairs from its own breakdowns (resumable).
cd /home/dsyang/political-podcast-corpus
for m in gpt-4o-mini-2024-07-18 gpt-4.1-mini-2025-04-14 gpt-5.4-mini-2026-03-17; do
  .venv/bin/python step4_ideology/drift_experiment.py extract --model $m --workers 12
  .venv/bin/python step4_ideology/drift_experiment.py compare --model $m --own-extraction --workers 12
done
echo "OWN DONE $(date)"
