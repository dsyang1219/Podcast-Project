#!/bin/bash
# Drift experiment: rubric and pairwise arms under three mini-tier generations (resumable; rerun to continue).
cd /home/dsyang/political-podcast-corpus
for m in gpt-4o-mini-2024-07-18 gpt-4.1-mini-2025-04-14 gpt-5.4-mini-2026-03-17; do
  .venv/bin/python step4_ideology/drift_experiment.py rubric  --model $m --workers 12
  .venv/bin/python step4_ideology/drift_experiment.py compare --model $m --workers 12
done
echo "ALL DONE $(date)"
