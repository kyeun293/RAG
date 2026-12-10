#!/bin/bash
# 12/10: agent candidate A2 = BookRAG v2 + Comp-noHyDE + G with the fixed front v5 call.
# Same as Comp-noHyDE in ../mmlu_bookrag_plus/logs/run_plus2_dev.sh except the plans: front v5 run1
# (logs/front_v5_run1_dev.jsonl) instead of the old Formulator. retrieve_plus.py makes the 6-chunk pool,
# compress.py keeps sentences by similarity to the question only (no HyDE passage, 1,500 chars, no LLM call).
# Agent = G: 3 reasoning-low calls (T=1.0) + combined salvage. Calls per question: front 1 + agent max 4 = max 5.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
C=$(pwd)
R=../mmlu_rag2
echo "=== retrieval start $(date -Is)"
(cd ../mmlu_bookrag_plus && $P -u retrieve_plus.py --kbs textbooks wiki --split dev --workers 6 --resume \
   --plans-from $C/logs/front_v5_run1_dev.jsonl --output $C/logs/retr_front_v5_plus_tw_dev.jsonl | grep -v "^mmlupro-")
echo "=== compress start $(date -Is)"
(cd ../mmlu_bookrag_plus && $P -u compress.py --retr $C/logs/retr_front_v5_plus_tw_dev.jsonl \
   --output $C/logs/comp_nohyde_front_v5_tw_dev.jsonl | tail -1)
echo "=== reasoning low start $(date -Is)"
$P -u $R/run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
   --hits-from logs/comp_nohyde_front_v5_tw_dev.jsonl --output results/compnohyde_front_v5_tw_re-low_vote_t10_dev.csv --log-dir logs
echo "=== reasoning end $(date -Is) exit $?"
$P -u $R/salvage.py --combined --log logs/compnohyde_front_v5_tw_re-low_vote_t10_dev.jsonl --temperature 1.0 --resume
echo "=== salvage end $(date -Is) exit $?"
$P $R/analyze.py logs/compnohyde_front_v5_tw_re-low_vote_t10_dev.jsonl
