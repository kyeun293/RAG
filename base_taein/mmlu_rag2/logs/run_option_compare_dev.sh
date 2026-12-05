#!/bin/bash
# 12/05: weak-vote re-decision (5th call) on G = low reasoning x3 + combined salvage, with / without per-option passages.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
for V in ev-none noev-none ev-low noev-low; do
  echo "=== compare $V start $(date -Is)"
  $P option_compare.py --log logs/g_re-low_vote_t10_dev.jsonl --variant $V
  echo "=== compare $V end $(date -Is) exit $?"
done
