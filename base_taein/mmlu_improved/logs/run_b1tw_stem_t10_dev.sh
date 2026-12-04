#!/bin/bash
# B1-TW majority vote on dev with the retrieval query = question stem (options removed).
# n=3, temperature 1.0; answer messages unchanged (whole prompt + context).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
echo "=== start $(date -Is)"
$P run_vote.py --mode rag --kb both --query stem --split dev --n 3 --temperature 1.0 --workers 8 \
   --output results/b1tw_stem_vote_t10_dev.csv
echo "=== end $(date -Is) exit $?"
