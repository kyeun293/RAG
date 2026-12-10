#!/bin/bash
# 12/10: agent candidate A1 = existing BookRAG v2 + G with the fixed front v5 call.
# Retrieval = logs/retr_front_v5_tw_dev.jsonl (front v5 run1 plans, BookRAG-TW v2, made for C3b on 12/08).
# Agent = G, same as ../mmlu_bookrag/logs/run_g_tw_v2_dev.sh: 3 reasoning-low calls (T=1.0) + combined salvage.
# Calls per question: front 1 + agent max 4 = max 5.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
R=../mmlu_rag2
echo "=== reasoning low start $(date -Is)"
$P -u $R/run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
   --hits-from logs/retr_front_v5_tw_dev.jsonl --output results/g_front_v5_tw_re-low_vote_t10_dev.csv --log-dir logs
echo "=== reasoning end $(date -Is) exit $?"
$P -u $R/salvage.py --combined --log logs/g_front_v5_tw_re-low_vote_t10_dev.jsonl --temperature 1.0 --resume
echo "=== salvage end $(date -Is) exit $?"
$P $R/analyze.py logs/g_front_v5_tw_re-low_vote_t10_dev.jsonl
