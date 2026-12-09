#!/bin/bash
# Front call, two runs of one version (+ sub-field map). Usage: logs/run_front2.sh <version>
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
for r in run1 run2; do
  $P -u front.py --split dev --version $1 --output logs/front_$1_${r}_dev.jsonl
  $P front_eval.py logs/front_$1_${r}_dev.jsonl
done
