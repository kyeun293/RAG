#!/bin/bash
# 12/08: front v4 (+ subfield map, "v4m") acceptance runs.
#  1) v4 repeated once (C1/C2 stability; T=0 is not deterministic)
#  2) BookRAG-TW v2 retrieval with the v4m plans (../mmlu_bookrag/run_retrieve.py --plans-from, unchanged)
#  3) C3b: D1 on dev 150 (../mmlu_rag2/evidence.py, unchanged) for the new retrieval and, as a
#     same-session control, for the current Formulator's v2 retrieval
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
C=$(pwd)/logs
echo "=== front v4 rerun $(date -Is)"
$P -u front.py --split dev --version v4 --output $C/front_v4_rerun1_dev.jsonl
$P front.py --reparse $C/front_v4_rerun1_dev.jsonl --output $C/front_v4m_rerun1_dev.jsonl
cp $C/front_v4_rerun1_dev.meta.json $C/front_v4m_rerun1_dev.meta.json
$P front_eval.py $C/front_v4m_rerun1_dev.jsonl
echo "=== retrieval $(date -Is)"
cd ../mmlu_bookrag
$P -u run_retrieve.py --kbs textbooks wiki --split dev --plans-from $C/front_v4m_dev.jsonl \
   --output $C/retr_front_v4m_tw_dev.jsonl | tail -2
cd ../mmlu_rag2
echo "=== D1 new $(date -Is)"
$P -u evidence.py --hits-from $C/retr_front_v4m_tw_dev.jsonl --output $C/d1_front_v4m_tw_dev150.jsonl | tail -5
echo "=== D1 control (current Formulator, v2 retrieval) $(date -Is)"
$P -u evidence.py --hits-from ../mmlu_bookrag/logs/retr_bookrag_tw_v2_dev.jsonl --output $C/d1_bookrag_tw_v2_rejudge_dev150.jsonl | tail -5
echo "=== end $(date -Is)"
