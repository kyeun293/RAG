#!/bin/bash
# Overnight chain (12/05-06). Run: setsid nohup logs/run_overnight.sh > logs/overnight.out 2>&1 &
# 1) wait for the textbook embedding (logs/run_build_textbooks.sh) to finish
# 2) in parallel: (a) wiki tree index embedding + aux, then BookRAG-TW dev;
#                 (b) BookRAG-T dev: Formulator + retrieval, then answers as the B1-TW vote of attempt 1
#                     (reasoning none, n=3, T=1.0, B1 prompt + context) -> compare with b1tw 63.8%, B0 vote 67.2%
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
G=../mmlu_rag2/run_gen.py
echo "start $(date -Is)"
while pgrep -f "build_tree_index.py --kb textbooks" > /dev/null; do sleep 60; done
grep -q '"status": "complete"' index/textbooks/build_meta.json || { echo "textbook index not complete"; exit 1; }
echo "textbooks index complete $(date -Is)"
$P build_aux.py --kb textbooks || exit 1

answer() {  # $1 = retrieval log name (without .jsonl), $2 = output name
  $P $G --split dev --n 3 --temperature 1.0 --reasoning-effort none \
    --hits-from logs/$1.jsonl --output results/$2.csv --log-dir logs --workers 8
}

(
  echo "[T] retrieval $(date -Is)"
  $P run_retrieve.py --kbs textbooks --split dev --output logs/retr_bookrag_t_dev.jsonl \
    && echo "[T] answers $(date -Is)" && answer retr_bookrag_t_dev bookrag_t_none_vote_t10_dev
  echo "[T] done $(date -Is)"
) > logs/overnight_t.out 2>&1 &

(
  echo "[W] wiki embedding $(date -Is)"
  $P build_tree_index.py --kb wiki --workers 2 && $P build_aux.py --kb wiki || exit 1
  echo "[TW] retrieval $(date -Is)"
  $P run_retrieve.py --kbs textbooks wiki --split dev --output logs/retr_bookrag_tw_dev.jsonl \
    && echo "[TW] answers $(date -Is)" && answer retr_bookrag_tw_dev bookrag_tw_none_vote_t10_dev
  echo "[TW] done $(date -Is)"
) > logs/overnight_w.out 2>&1 &
wait
echo "all done $(date -Is)"
