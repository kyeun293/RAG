#!/bin/bash
# 12/05: (B) combined salvage call with reasoning minimal / low; (A) retrieval variants + D1 on the 170 questions with 3/3 truncated (low).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
L=logs/g_re-low_vote_t10_dev.jsonl
for E in minimal low; do
  echo "=== salvage effort $E start $(date -Is)"
  $P salvage.py --combined --effort $E --tag _eff-$E --log $L --temperature 1.0
  echo "=== salvage effort $E end $(date -Is) exit $?"
done
$P analyze.py $L | grep -E "all-one"
for V in full stem option rtail nbr hyde; do
  echo "=== retr $V start $(date -Is)"
  $P retrieve_variants.py --qids logs/qids_low_cut3.txt --variant $V
  $P evidence.py --qids logs/qids_low_cut3.txt --hits-from logs/retr_$V.jsonl --wrong-log $L --output logs/d1_$V\_cut3.jsonl
  echo "=== retr $V end $(date -Is) exit $?"
done
