#!/bin/bash
# Two more B0 samples per dev question (T=1.0, reasoning none), same prompt and settings as
# mmlu_improved b0_vote_t10_dev (3 samples). Combined offline into N=4/5 votes (sc_domain.py).
cd "$(dirname "$0")/../../mmlu_improved"
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
D=../mmlu_baselines
echo "=== start $(date -Is)"
$P run_vote.py --mode llm --split dev --n 2 --temperature 1.0 --workers 8 \
   --output $D/results/b0_extra2_t10_dev.csv --log $D/logs/b0_extra2_t10_dev.jsonl
echo "=== end $(date -Is) exit $?"
