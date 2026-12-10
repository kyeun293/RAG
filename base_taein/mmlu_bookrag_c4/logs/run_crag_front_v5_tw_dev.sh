#!/bin/bash
# 12/10: agent candidates A3 = CRAG + G2, A4 = CRAGk + G2, with the fixed front v5 call.
# Same as CRAG / CRAGk in ../mmlu_bookrag_plus/logs/run_plus_dev.sh, run_plus2_dev.sh except the pool:
# the 6-chunk pool of logs/retr_front_v5_plus_tw_dev.jsonl (front v5 run1 plans, no HyDE passage)
# instead of the old Formulator + HyDE retrieval.
# Calls per question: front 1 + evaluator 1 + reasoning 2 + combined salvage <= 1 = max 5.
# Questions with no label-2 passage reuse the first 2 samples of the no-retrieval G log (same B0 messages).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
C=$(pwd)
R=../mmlu_rag2
X=../mmlu_bookrag_plus
G=$R/logs/g_re-low_vote_t10_dev.jsonl
RETR=$C/logs/retr_front_v5_plus_tw_dev.jsonl
gen() {  # $1 hits file, $2 run name, $3 qids
  $P -u $R/run_gen.py --split dev --n 2 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
     --hits-from $1 --output results/$2.csv --log-dir logs --qids $3 > logs/$2.out 2>&1
  echo "=== $2 reasoning end $(date -Is) exit $?"
}
salv() { $P -u $R/salvage.py --combined --log $1 --temperature 1.0 --resume > ${1%.jsonl}.salvage.out 2>&1
         echo "=== salvage $1 end $(date -Is) exit $?"; }
echo "=== start $(date -Is)"
run() {  # $1 name (crag / cragk), $2 extra crag.py flag
  (cd $X && $P -u crag.py $2 --retr $RETR --output $C/logs/$1_front_v5_tw_dev.jsonl > $C/logs/$1_front_v5_tw_dev.out 2>&1)
  echo "=== $1 evaluator end $(date -Is)"; tail -1 logs/$1_front_v5_tw_dev.out
  gen logs/$1_front_v5_tw_dev.strips.jsonl $1_front_v5_strips_re-low_n2_dev logs/$1_front_v5_tw_dev.qids
  $P $X/make_log.py --base $G --n 2 --override logs/$1_front_v5_strips_re-low_n2_dev.jsonl \
     --output logs/$1_front_v5_strips_g2_dev.jsonl
  salv logs/$1_front_v5_strips_g2_dev.jsonl
}
run crag "" &
run cragk --keyed &
wait
echo "=== all done $(date -Is)"
cd $X && $P compare_runs.py G2=logs/g2_dev.jsonl CRAG=logs/crag_strips_g2_dev.jsonl CRAGk=logs/crag2_strips_g2_dev.jsonl \
   A3=$C/logs/crag_front_v5_strips_g2_dev.jsonl A4=$C/logs/cragk_front_v5_strips_g2_dev.jsonl \
   --extra-calls=CRAG:2 --extra-calls=CRAGk:2 --extra-calls=A3:2 --extra-calls=A4:2
