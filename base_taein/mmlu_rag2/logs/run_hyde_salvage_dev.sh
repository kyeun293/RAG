#!/bin/bash
# 12/05: HyDE retrieval (1 call) for the 296 questions with any truncated sample, then combined salvage with those 5 passages.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
L=logs/g_re-low_vote_t10_dev.jsonl
echo "=== hyde retrieval start $(date -Is)"
$P retrieve_variants.py --qids logs/qids_low_anycut.txt --variant hyde
mv logs/retr_hyde.jsonl logs/retr_hyde_anycut.jsonl
echo "=== salvage hyde start $(date -Is)"
$P salvage.py --combined --hits-file logs/retr_hyde_anycut.jsonl --tag _hyde --log $L --temperature 1.0
echo "=== salvage hyde end $(date -Is) exit $?"
$P analyze.py $L | grep all-one
