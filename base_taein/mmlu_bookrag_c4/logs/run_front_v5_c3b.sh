#!/bin/bash
# 12/08: C3b for front v5 (run1 plans): BookRAG-TW v2 retrieval (--plans-from) + D1 dev 150.
# Control = logs/d1_bookrag_tw_v2_rejudge_dev150.jsonl (same day, logs/run_front_c3b.sh).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
C=$(pwd)/logs
cd ../mmlu_bookrag
$P -u run_retrieve.py --kbs textbooks wiki --split dev --plans-from $C/front_v5_run1_dev.jsonl \
   --output $C/retr_front_v5_tw_dev.jsonl | tail -1
cd ../mmlu_rag2
$P -u evidence.py --hits-from $C/retr_front_v5_tw_dev.jsonl --output $C/d1_front_v5_tw_dev150.jsonl | tail -6
cd $C/..
$P d1_compare.py $C/d1_front_v5_tw_dev150.jsonl $C/d1_bookrag_tw_v2_rejudge_dev150.jsonl
