#!/bin/bash
# 12/06: BookRAG-TW passages (logs/retr_bookrag_tw_dev.jsonl, Formulator 1 call) as context of the
# 3 reasoning-low calls (mmlu_rag2 run_gen.py) -> combined salvage (salvage.py, none). Max 1+3+1 = 5 calls.
# Compared with G without retrieval (mmlu_rag2 logs/g_re-low_vote_t10_dev.*).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
R=../mmlu_rag2
echo "=== reasoning low start $(date -Is)"
$P -u $R/run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
   --hits-from logs/retr_bookrag_tw_dev.jsonl --output results/bookrag_tw_re-low_vote_t10_dev.csv --log-dir logs
echo "=== reasoning end $(date -Is) exit $?"
$P -u $R/salvage.py --combined --log logs/bookrag_tw_re-low_vote_t10_dev.jsonl --temperature 1.0 --resume
echo "=== salvage end $(date -Is) exit $?"
$P $R/analyze.py logs/bookrag_tw_re-low_vote_t10_dev.jsonl
