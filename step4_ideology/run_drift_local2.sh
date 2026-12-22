#!/bin/bash
# GPU queue, sequential: Qwen3-14B redoes the extraction and judges from it; then Qwen3-32B (shard-wise loader) does all four steps. Resumable.
cd /home/dsyang/political-podcast-corpus
D=step4_ideology/drift_experiment.py
.venv/bin/python $D extract --model local:Qwen/Qwen3-14B --batch 32 --chunk 640
.venv/bin/python $D compare --model local:Qwen/Qwen3-14B --own-extraction --batch 32 --chunk 640
.venv/bin/python $D rubric  --model local:Qwen/Qwen3-32B --shardwise --batch 32 --chunk 640
.venv/bin/python $D compare --model local:Qwen/Qwen3-32B --shardwise --batch 32 --chunk 640
.venv/bin/python $D extract --model local:Qwen/Qwen3-32B --shardwise --batch 24 --chunk 480
.venv/bin/python $D compare --model local:Qwen/Qwen3-32B --shardwise --own-extraction --batch 32 --chunk 640
echo "LOCAL2 DONE $(date)"
