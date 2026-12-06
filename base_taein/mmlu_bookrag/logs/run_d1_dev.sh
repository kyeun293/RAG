#!/bin/bash
# 12/06: D1 evidence rate (analysis only; judge sees the gold answer) of BookRAG retrieval,
# using ../mmlu_rag2/evidence.py unchanged. Sets: the 170 dev questions whose 3 G (low) samples were
# all cut off, and the fixed 150-question dev sample. B1 (whole prompt) on the 170 is judged again
# as a same-session control (judge repeatability was 45.0 -> 37.6% on the same HyDE passages).
cd "$(dirname "$0")/../../mmlu_rag2"
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
B=../mmlu_bookrag/logs
G=logs/g_re-low_vote_t10_dev.jsonl
for v in t tw tw_v2; do
  echo "=== cut3 $v $(date -Is)"
  $P -u evidence.py --hits-from $B/retr_bookrag_${v}_dev.jsonl --qids logs/qids_low_cut3.txt \
     --wrong-log $G --output $B/d1_bookrag_${v}_cut3.jsonl
done
echo "=== cut3 B1 control $(date -Is)"
$P -u evidence.py --hits-from logs/retr_full.jsonl --qids logs/qids_low_cut3.txt \
   --wrong-log $G --output $B/d1_b1_rerun_cut3.jsonl
for v in t tw tw_v2; do
  echo "=== dev150 $v $(date -Is)"
  $P -u evidence.py --hits-from $B/retr_bookrag_${v}_dev.jsonl --output $B/d1_bookrag_${v}_dev150.jsonl
done
echo "=== end $(date -Is)"
