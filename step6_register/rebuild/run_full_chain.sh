#!/usr/bin/env bash
# After the whole-transcript pass: all-speech measure, then every table with the full column added, then the report.
cd "$(dirname "$0")/../.."
L=step6_register/rebuild/logrun.sh; R=data/output/rebuild
for i in 0 1 2 3; do while [ ! -f $R/mfte_full/shard${i}_MFTE/Statistics/counts_raw.csv ]; do sleep 120; done; done
echo "full statistics present $(date -u +%FT%TZ)"
$L .venv/bin/python step6_register/rebuild/rebuild_measures.py --parts full host > $R/rebuild_measures_full.log 2>&1 || exit 1
$L .venv/bin/python step7_audience/10_rebuild/listener_directed.py > $R/listener_directed.log 2>&1 || exit 1
$L .venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B > $R/addressee_report.log 2>&1 || exit 1
$L .venv/bin/python step6_register/rebuild/rebuild_checks.py --placebos 300 > $R/rebuild_checks_full.log 2>&1 || exit 1
$L .venv/bin/python step7_audience/10_rebuild/external_rebuild.py > $R/external_rebuild.log 2>&1 || exit 1
$L .venv/bin/python step7_audience/10_rebuild/audience_rebuild.py > $R/audience_rebuild.log 2>&1 || exit 1
.venv/bin/python step7_audience/10_rebuild/write_report.py > $R/write_report.log 2>&1
echo "FULL CHAIN DONE $(date -u +%FT%TZ)"
