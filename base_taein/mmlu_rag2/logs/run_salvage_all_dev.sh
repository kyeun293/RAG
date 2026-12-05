#!/bin/bash
# 12/05: combined salvage (one call per question with all truncated reasonings) on the low / medium / RAG-medium logs.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
for L in g_re-low_vote_t10_dev g_re-medium_vote_t10_dev rag_tw_re-medium_vote_t10_dev; do
  echo "=== salvage_all $L start $(date -Is)"
  $P salvage.py --combined --log logs/$L.jsonl --temperature 1.0 --resume
  echo "=== salvage_all $L end $(date -Is) exit $?"
done
