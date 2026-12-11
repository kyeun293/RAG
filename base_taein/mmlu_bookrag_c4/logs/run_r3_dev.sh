#!/bin/bash
# README 3.5: T07, SHUF, BUDGET at the same time (6 workers each), then salvage and comparison.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
one() {
  v=$1
  for try in 1 2 3; do
    $P -u gen3.py --variant $v --output logs/r3_${v}_dev.jsonl > logs/r3_${v}_dev.gen$try.out 2>&1 && break
  done
  for try in 1 2 3; do
    $P -u gen3.py --variant $v --output logs/r3_${v}_dev.jsonl --salvage > logs/r3_${v}_dev.salv$try.out 2>&1 && break
  done
  echo "=== $v end $(date -Is)"
}
echo "=== start $(date -Is)"
one T07 & one SHUF & one BUDGET & wait
L=../mmlu_rag2/logs/g_re-low_vote_t10_dev
$P ../mmlu_bookrag_plus/compare_runs.py G=$L.jsonl "Grerun=$L.jsonl:$L.salvage_all_rerun.jsonl" \
   T07=logs/r3_T07_dev.jsonl SHUF=logs/r3_SHUF_dev.jsonl BUDGET=logs/r3_BUDGET_dev.jsonl | tee logs/compare_r3.out
echo "=== end $(date -Is)"
