#!/bin/bash
# 12/05: D1 for HyDE retrieval at k=20 on the 170 cut3 questions. Saved HyDE queries (no new HyDE call),
# top-20 judged in groups of 5 (same judge format as k=5). Analysis only (uses gold). workers 3 to leave room
# for the concurrent run_hyde_rag_dev.sh.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
# The 12/05 run executed the same code from a temporary copy (scratchpad hyde_k20.py); now hyde_topk.py.
$P hyde_topk.py || exit 1
for g in 1-5 6-10 11-15 16-20; do
  echo "=== ranks $g $(date -Is)"
  $P evidence.py --qids logs/qids_low_cut3.txt --hits-from logs/retr_hyde_k20_cut3_r$g.jsonl \
     --output logs/d1_hyde_k20_cut3_r$g.jsonl --workers 3 --wrong-log logs/g_re-low_vote_t10_dev.jsonl
done
echo "=== done $(date -Is)"
