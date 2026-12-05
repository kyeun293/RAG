#!/bin/bash
# 12/05 evening: HyDE (1 call) -> top-5 textbooks+wiki as context of the 3 reasoning-low calls -> combined salvage (max 5 calls).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
echo "=== hyde dev start $(date -Is)"
$P retrieve_variants.py --qids logs/qids_dev.txt --variant hyde
mv logs/retr_hyde.jsonl logs/retr_hyde_dev.jsonl
echo "=== rag hyde low start $(date -Is)"
$P run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort low --workers 8 --resume \
   --hits-from logs/retr_hyde_dev.jsonl --output results/rag_hyde_re-low_vote_t10_dev.csv
echo "=== rag hyde low end $(date -Is) exit $?"
$P salvage.py --combined --log logs/rag_hyde_re-low_vote_t10_dev.jsonl --temperature 1.0 --resume
echo "=== salvage end $(date -Is) exit $?"
$P analyze.py logs/rag_hyde_re-low_vote_t10_dev.jsonl
