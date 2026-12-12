#!/bin/bash
# dev 500: Call 1 (shared) -> retrieval (no LLM) -> Calls 2-5 for each arm, sequentially (shared RPM).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
echo "=== start $(date -Is)"
$P run_cbq.py call1 --split dev || exit 1
echo "=== call1 done $(date -Is)"
$P run_cbq.py retrieve --split dev || exit 1
echo "=== retrieve done $(date -Is)"
for arm in hq cb h0 dq d0; do
  $P run_cbq.py answer --split dev --arm $arm
  echo "=== $arm done $(date -Is) exit $?"
done
