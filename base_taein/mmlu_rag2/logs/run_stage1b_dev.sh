#!/bin/bash
# 12/05: (1) salvage truncated samples of the effort runs, (2) short-reasoning prompt on the 172 always-truncated questions.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
for E in medium low high; do
  echo "=== salvage $E start $(date -Is)"
  $P salvage.py --log logs/g_re-${E}_vote_t10_dev.jsonl --temperature 1.0 --resume
  echo "=== salvage $E end $(date -Is) exit $?"
done
echo "=== short start $(date -Is)"
$P run_gen.py --split dev --n 1 --temperature 1.0 --reasoning-effort medium --short --workers 8 --resume \
   --qids logs/qids_medium_cut3.txt --output results/g_re-medium_short_n1_cut3_dev.csv
echo "=== short end $(date -Is) exit $?"
