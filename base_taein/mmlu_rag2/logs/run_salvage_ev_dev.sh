#!/bin/bash
# 12/05: combined salvage on the low log, (1) with per-option passages, (2) repeated without passages (noise check).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
L=logs/g_re-low_vote_t10_dev.jsonl
echo "=== salvage_all_ev start $(date -Is)"
$P salvage.py --combined --option-evidence --log $L --temperature 1.0
echo "=== salvage_all_ev end $(date -Is) exit $?"
echo "=== salvage_all_rerun start $(date -Is)"
$P salvage.py --combined --tag _rerun --log $L --temperature 1.0
echo "=== salvage_all_rerun end $(date -Is) exit $?"
$P analyze.py $L
