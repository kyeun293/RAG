#!/bin/bash
# 12/11 (README 3.6): FG and FGOE at the same time (front_g.py, 6 workers each), front v5 run1 output used
# in every agent call; then combined salvage (FGOE: per-option passages from the front domain) and comparison.
# Calls per question: front 1 + reasoning 3 + salvage <= 1 = max 5.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
one() {
  v=$1; t=$(echo $v | tr A-Z a-z)
  for try in 1 2 3; do
    $P -u front_g.py --variant $v --output logs/${t}_dev.jsonl > logs/${t}_dev.gen$try.out 2>&1 && break
  done
  for try in 1 2 3; do
    $P -u front_g.py --variant $v --output logs/${t}_dev.jsonl --salvage > logs/${t}_dev.salv$try.out 2>&1 && break
  done
  echo "=== $v end $(date -Is)"
}
echo "=== start $(date -Is)"
one FG & one FGOE & wait
L=../mmlu_rag2/logs/g_re-low_vote_t10_dev
$P ../mmlu_bookrag_plus/compare_runs.py G=$L.jsonl "Grerun=$L.jsonl:$L.salvage_all_rerun.jsonl" \
   "Goe=$L.jsonl:$L.salvage_all_ev.jsonl" FG=logs/fg_dev.jsonl FGOE=logs/fgoe_dev.jsonl | tee logs/compare_fg.out
echo "=== end $(date -Is)"
