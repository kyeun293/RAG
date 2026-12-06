#!/bin/bash
# 12/06: BookRAG v2 retrieval (structure score independent of the chunk's own text score, no one-word
# option entities, 3 chunks / 3,000 chars), Formulator plans reused from logs/retr_bookrag_tw_dev.jsonl
# (the system's 1 Formulator call), then G: 3 reasoning-low calls + combined salvage. Max 1+3+1 = 5 calls.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
R=../mmlu_rag2
echo "=== retrieval v2 start $(date -Is)"
$P -u run_retrieve.py --kbs textbooks wiki --split dev --plans-from logs/retr_bookrag_tw_dev.jsonl \
   --output logs/retr_bookrag_tw_v2_dev.jsonl --resume | grep -v "^mmlupro-"
echo "=== reasoning low start $(date -Is)"
$P -u $R/run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
   --hits-from logs/retr_bookrag_tw_v2_dev.jsonl --output results/bookrag_tw_v2_re-low_vote_t10_dev.csv --log-dir logs
echo "=== reasoning end $(date -Is) exit $?"
$P -u $R/salvage.py --combined --log logs/bookrag_tw_v2_re-low_vote_t10_dev.jsonl --temperature 1.0 --resume
echo "=== salvage end $(date -Is) exit $?"
$P $R/analyze.py logs/bookrag_tw_v2_re-low_vote_t10_dev.jsonl
