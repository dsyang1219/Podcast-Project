#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
L=step6_register/rebuild/logrun.sh; R=data/output/rebuild
$L .venv/bin/python step7_audience/10_rebuild/external_rebuild.py > $R/external_rebuild.log 2>&1
$L .venv/bin/python step7_audience/10_rebuild/audience_rebuild.py > $R/audience_rebuild.log 2>&1
echo "AUDIENCE CHAIN DONE $(date -u +%FT%TZ)"
