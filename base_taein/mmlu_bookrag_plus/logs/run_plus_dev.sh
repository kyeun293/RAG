#!/bin/bash
# 12/06: BookRAG + {HyDE, CRAG, compression} on dev 500, answers by G (reasoning low, T=1.0, combined salvage).
# Waits for logs/retr_hyde_tw_dev.jsonl (run_retr_hyde_dev.sh), then runs three branches in parallel.
#   A  HyDE:        Formulator(+HyDE) 1 + reasoning 3 + salvage <=1 = <=5
#   B  compression: Formulator(+HyDE) 1 + reasoning 3 + salvage <=1 = <=5 (sentence selection by embeddings)
#   C  CRAG:        Formulator(+HyDE) 1 + evaluator 1 + reasoning 2 + salvage <=1 = <=5
#      questions without a label-2 passage reuse the first 2 samples of the no-retrieval G log
#      (same B0 messages); baselines with 2 samples: G2 (no retrieval) and HyDE-G2.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
R=../mmlu_rag2
G=$R/logs/g_re-low_vote_t10_dev.jsonl
while [ "$(grep -c . logs/retr_hyde_tw_dev.jsonl)" -lt 500 ] || pgrep -f retrieve_plus.py >/dev/null; do sleep 30; done
echo "=== retrieval done $(date -Is)"

gen() {  # $1 hits file, $2 run name, $3 n, [$4 qids]
  $P -u $R/run_gen.py --split dev --n $3 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
     --hits-from $1 --output results/$2.csv --log-dir logs ${4:+--qids $4} > logs/$2.out 2>&1
  echo "=== $2 reasoning end $(date -Is) exit $?"
}
salv() { $P -u $R/salvage.py --combined --log $1 --temperature 1.0 --resume > ${1%.jsonl}.salvage.out 2>&1
         echo "=== salvage $1 end $(date -Is) exit $?"; }

( gen logs/retr_hyde_tw_dev.jsonl hyde_re-low_vote_t10_dev 3
  salv logs/hyde_re-low_vote_t10_dev.jsonl
  $P make_log.py --base logs/hyde_re-low_vote_t10_dev.jsonl --n 2 --output logs/hyde_g2_dev.jsonl
  salv logs/hyde_g2_dev.jsonl ) &

( $P -u compress.py --retr logs/retr_hyde_tw_dev.jsonl --output logs/comp_hyde_tw_dev.jsonl > logs/comp_hyde_tw_dev.out 2>&1
  tail -1 logs/comp_hyde_tw_dev.out
  gen logs/comp_hyde_tw_dev.jsonl comp_re-low_vote_t10_dev 3
  salv logs/comp_re-low_vote_t10_dev.jsonl ) &

( $P -u crag.py --retr logs/retr_hyde_tw_dev.jsonl --output logs/crag_hyde_tw_dev.jsonl > logs/crag_hyde_tw_dev.out 2>&1
  tail -1 logs/crag_hyde_tw_dev.out
  $P make_log.py --base $G --n 2 --output logs/g2_dev.jsonl
  salv logs/g2_dev.jsonl
  gen logs/crag_hyde_tw_dev.strips.jsonl crag_strips_re-low_n2_dev 2 logs/crag_hyde_tw_dev.qids
  $P make_log.py --base $G --n 2 --override logs/crag_strips_re-low_n2_dev.jsonl --output logs/crag_strips_g2_dev.jsonl
  salv logs/crag_strips_g2_dev.jsonl ) &
wait
echo "=== all done $(date -Is)"
$P compare_runs.py G=$G G2=logs/g2_dev.jsonl HyDE=logs/hyde_re-low_vote_t10_dev.jsonl HyDE-G2=logs/hyde_g2_dev.jsonl \
   Comp=logs/comp_re-low_vote_t10_dev.jsonl CRAG=logs/crag_strips_g2_dev.jsonl \
   --extra-calls=HyDE:1 --extra-calls=HyDE-G2:1 --extra-calls=Comp:1 --extra-calls=CRAG:2
