#!/usr/bin/env bash
# CPU chain for the host-only measures, started once the last host shard has written its statistics.
cd "$(dirname "$0")/../.."
L=step6_register/rebuild/logrun.sh; R=data/output/rebuild
while [ ! -f $R/mfte_host/shard0_MFTE/Statistics/counts_raw.csv ]; do sleep 60; done
echo "shard0 statistics present $(date -u +%FT%TZ)"
$L .venv/bin/python step6_register/rebuild/align_host_tags.py > $R/align_host_tags.log 2>&1 || exit 1
$L .venv/bin/python step6_register/rebuild/rebuild_measures.py --parts host > $R/rebuild_measures_host.log 2>&1 || exit 1
$L .venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B > $R/addressee_report.log 2>&1 || exit 1
$L .venv/bin/python step6_register/rebuild/rebuild_checks.py --measures frozen host monologue monologue15 monologue60 --placebos 300 > $R/rebuild_checks_host.log 2>&1 || exit 1
echo "HOST CHAIN DONE $(date -u +%FT%TZ)"
