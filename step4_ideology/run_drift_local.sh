#!/bin/bash
# Open-weight judge (Qwen3-14B, transformers bf16 on the GB10) for both arms of the drift experiment; resumable.
cd /home/dsyang/political-podcast-corpus
.venv/bin/python step4_ideology/drift_experiment.py rubric  --model local:Qwen/Qwen3-14B --batch 32 --chunk 640
.venv/bin/python step4_ideology/drift_experiment.py compare --model local:Qwen/Qwen3-14B --batch 32 --chunk 640
echo "LOCAL DONE $(date)"
