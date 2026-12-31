#!/usr/bin/env bash
# GPU queue for the December 2026 rebuild, sequential so the open-weights judge and the taggers never share the memory pool:
#   1. addressee labels with Qwen3-32B (two passes over the passage sample);
#   2. MFTE on host-only speech (4 shards under the memory-guarding, temperature-gated supervisor);
#   3. MFTE on the whole transcripts the September run did not tag.
# Every step is timed into data/output/rebuild/command_log.tsv. Resumable: each step skips what exists.
cd "$(dirname "$0")/../.."
L=step6_register/rebuild/logrun.sh
R=data/output/rebuild
$L .venv/bin/python step6_register/rebuild/addressee.py label --model local:Qwen/Qwen3-32B --shardwise --batch 32 --chunk 640 > $R/addressee_label.log 2>&1
OUT=$R/mfte_host SHARDS=4 $L bash step6_register/mfte_supervise.sh > $R/mfte_host_supervise.log 2>&1
OUT=$R/mfte_full SHARDS=4 $L bash step6_register/mfte_supervise.sh > $R/mfte_full_supervise.log 2>&1
echo "REBUILD GPU QUEUE DONE $(date -u +%FT%TZ)" >> $R/command_log.tsv
