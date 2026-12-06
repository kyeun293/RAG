#!/bin/bash
# 12/06 second round on dev 500 (answers: G, reasoning low, T=1.0, combined salvage).
#   CRAGk   CRAG with the keyed evaluator output (all 500 judged again; 2 reasoning samples)
#   Comp-noHyDE  compression on BookRAG v2 retrieval (v1 Formulator plans reused, no HyDE), scored by the question only
#   Comp800 compression on the HyDE retrieval, budget 800 chars
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
R=../mmlu_rag2
G=$R/logs/g_re-low_vote_t10_dev.jsonl
gen() {  # $1 hits file, $2 run name, $3 n, [$4 qids]
  $P -u $R/run_gen.py --split dev --n $3 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
     --hits-from $1 --output results/$2.csv --log-dir logs ${4:+--qids $4} > logs/$2.out 2>&1
  echo "=== $2 reasoning end $(date -Is) exit $?"
}
salv() { $P -u $R/salvage.py --combined --log $1 --temperature 1.0 --resume > ${1%.jsonl}.salvage.out 2>&1
         echo "=== salvage $1 end $(date -Is) exit $?"; }
echo "=== start $(date -Is)"

( $P -u crag.py --keyed --retr logs/retr_hyde_tw_dev.jsonl --output logs/crag2_hyde_tw_dev.jsonl > logs/crag2_hyde_tw_dev.out 2>&1
  tail -1 logs/crag2_hyde_tw_dev.out
  gen logs/crag2_hyde_tw_dev.strips.jsonl crag2_strips_re-low_n2_dev 2 logs/crag2_hyde_tw_dev.qids
  $P make_log.py --base $G --n 2 --override logs/crag2_strips_re-low_n2_dev.jsonl --output logs/crag2_strips_g2_dev.jsonl
  salv logs/crag2_strips_g2_dev.jsonl ) &

( $P -u retrieve_plus.py --kbs textbooks wiki --split dev --workers 6 --plans-from ../mmlu_bookrag/logs/retr_bookrag_tw_dev.jsonl \
     --output logs/retr_nohyde_tw_dev.jsonl | grep -v "^mmlupro-"
  $P -u compress.py --retr logs/retr_nohyde_tw_dev.jsonl --output logs/comp_nohyde_tw_dev.jsonl > logs/comp_nohyde_tw_dev.out 2>&1
  tail -1 logs/comp_nohyde_tw_dev.out
  gen logs/comp_nohyde_tw_dev.jsonl compnohyde_re-low_vote_t10_dev 3
  salv logs/compnohyde_re-low_vote_t10_dev.jsonl ) &

( $P -u compress.py --budget 800 --retr logs/retr_hyde_tw_dev.jsonl --output logs/comp800_hyde_tw_dev.jsonl > logs/comp800_hyde_tw_dev.out 2>&1
  tail -1 logs/comp800_hyde_tw_dev.out
  gen logs/comp800_hyde_tw_dev.jsonl comp800_re-low_vote_t10_dev 3
  salv logs/comp800_re-low_vote_t10_dev.jsonl ) &
wait
echo "=== all done $(date -Is)"
$P compare_runs.py G=$G v2=../mmlu_bookrag/logs/bookrag_tw_v2_re-low_vote_t10_dev.jsonl HyDE=logs/hyde_re-low_vote_t10_dev.jsonl \
   Comp=logs/comp_re-low_vote_t10_dev.jsonl Comp-noHyDE=logs/compnohyde_re-low_vote_t10_dev.jsonl Comp800=logs/comp800_re-low_vote_t10_dev.jsonl \
   --extra-calls=v2:1 --extra-calls=HyDE:1 --extra-calls=Comp:1 --extra-calls=Comp-noHyDE:1 --extra-calls=Comp800:1
$P compare_runs.py G2=logs/g2_dev.jsonl HyDE-G2=logs/hyde_g2_dev.jsonl CRAG=logs/crag_strips_g2_dev.jsonl CRAGk=logs/crag2_strips_g2_dev.jsonl \
   --extra-calls=HyDE-G2:1 --extra-calls=CRAG:2 --extra-calls=CRAGk:2
