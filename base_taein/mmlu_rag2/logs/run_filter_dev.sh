#!/bin/bash
# 12/05: blind evidence filter (no gold) on all 500 dev questions, for HyDE passages and B1-TW passages.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
echo "=== filter hyde start $(date -Is)"
$P evidence.py --blind --qids logs/qids_dev.txt --hits-from logs/retr_hyde_dev.jsonl --output logs/filter_hyde_dev.jsonl
echo "=== filter b1tw start $(date -Is)"
$P evidence.py --blind --qids logs/qids_dev.txt --hits-from ../mmlu_improved/logs/b1tw_vote_t10_dev.jsonl --output logs/filter_b1tw_dev.jsonl
echo "=== filter end $(date -Is)"
