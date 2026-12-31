#!/usr/bin/env bash
# host-side chain after the coverage floor: measures -> listener-directed exposure -> addressee report -> checks -> external -> audience -> report
cd "$(dirname "$0")/../.."
L=step6_register/rebuild/logrun.sh; R=data/output/rebuild
$L .venv/bin/python step6_register/rebuild/rebuild_measures.py --parts host > $R/rebuild_measures_host.log 2>&1 || exit 1
$L .venv/bin/python step7_audience/10_rebuild/listener_directed.py > $R/listener_directed.log 2>&1 || exit 1
$L .venv/bin/python step6_register/rebuild/addressee.py report --model Qwen_Qwen3-32B > $R/addressee_report.log 2>&1 || exit 1
$L .venv/bin/python step6_register/rebuild/rebuild_checks.py --measures frozen host monologue monologue15 monologue60 --placebos 300 > $R/rebuild_checks_host.log 2>&1 || exit 1
$L .venv/bin/python step7_audience/10_rebuild/external_rebuild.py > $R/external_rebuild.log 2>&1 || exit 1
$L .venv/bin/python step7_audience/10_rebuild/audience_rebuild.py > $R/audience_rebuild.log 2>&1 || exit 1
.venv/bin/python step7_audience/10_rebuild/write_report.py > $R/write_report.log 2>&1
echo "HOST CHAIN 3 DONE $(date -u +%FT%TZ)"
