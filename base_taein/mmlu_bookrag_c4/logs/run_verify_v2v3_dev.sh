#!/bin/bash
# README 3.2 runs V2 (p1, passages, verifier effort minimal) and V3 (p2 neutral re-answer, passages, none).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
G=../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl
echo "=== V2 $(date -Is)"
$P -u verify.py --log $G --hits logs/optret_a_dev.jsonl --prompt p1 --effort minimal --output logs/ver_p1_ev_min_dev.jsonl
echo "=== V3 $(date -Is)"
$P -u verify.py --log $G --hits logs/optret_a_dev.jsonl --prompt p2 --output logs/ver_p2_ev_dev.jsonl
$P verify_report.py V1=logs/ver_p1_ev_dev.jsonl V0=logs/ver_p1_noev_dev.jsonl V2=logs/ver_p1_ev_min_dev.jsonl \
   V3=logs/ver_p2_ev_dev.jsonl | tee logs/report_v3.out
echo "=== end $(date -Is)"
