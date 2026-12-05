#!/bin/bash
# 12/05: reasoning medium + B1-TW context (passages reused from mmlu_improved b1tw_vote_t10_dev log), dev 500 x 3, then salvage.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
echo "=== rag medium start $(date -Is)"
$P run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort medium --workers 8 --resume \
   --hits-from ../mmlu_improved/logs/b1tw_vote_t10_dev.jsonl --output results/rag_tw_re-medium_vote_t10_dev.csv
echo "=== rag medium end $(date -Is) exit $?"
$P salvage.py --log logs/rag_tw_re-medium_vote_t10_dev.jsonl --temperature 1.0 --resume
echo "=== rag salvage end $(date -Is) exit $?"
