#!/bin/bash
# B0 majority vote on dev: n=3, temperature 0 / 0.7 / 1.0, run one after another.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
for T in 0 0.7 1.0; do
  TAG=$(echo "$T" | tr -d .)
  echo "=== T=$T start $(date -Is)"
  $P run_vote.py --mode llm --split dev --n 3 --temperature "$T" --workers 8 \
     --output results/b0_vote_t${TAG}_dev.csv
  echo "=== T=$T end $(date -Is) exit $?"
done
