#!/bin/bash
# Front call (domain + query rewriting) on dev 500. Usage: logs/run_front.sh <tag>
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
$P -u front.py --split dev --version $1 --output logs/front_$1_dev.jsonl && $P front_eval.py logs/front_$1_dev.jsonl
