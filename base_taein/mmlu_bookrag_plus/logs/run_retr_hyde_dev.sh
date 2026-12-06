#!/bin/bash
# 12/06: BookRAG v2 retrieval with the HyDE-extended Formulator (1 call per question).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
echo "=== retrieval start $(date -Is)"
$P -u retrieve_plus.py --kbs textbooks wiki --split dev --workers 6 --resume \
   --output logs/retr_hyde_tw_dev.jsonl | grep -v "^mmlupro-"
echo "=== retrieval end $(date -Is)"
