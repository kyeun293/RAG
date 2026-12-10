#!/bin/bash
# 12/10 night: README 3.1 (experiment E) then 3.2 (verifier V1 with passages, V0 without).
# All runs reuse the 3 reasoning samples of the no-retrieval G log; calls per question: front 1 + 3 + 1 = 5.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
G=../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl
echo "=== retrieval a (296 salvage questions) $(date -Is)"
$P -u option_retrieve.py --variant a --qids logs/qids_anycut_dev.txt --output logs/optret_a_dev.jsonl || exit 1
$P option_overlap.py --qids logs/qids_anycut_dev.txt a=logs/optret_a_dev.jsonl | tee logs/overlap_a.out
D=$(tail -1 logs/overlap_a.out)
if [ "$D" = "NEED c" ]; then
  echo "=== retrieval c (296) $(date -Is)"
  $P -u option_retrieve.py --variant c --qids logs/qids_anycut_dev.txt --output logs/optret_c_dev.jsonl || exit 1
  $P option_overlap.py --qids logs/qids_anycut_dev.txt a=logs/optret_a_dev.jsonl c=logs/optret_c_dev.jsonl | tee logs/overlap_ac.out
  D=$(tail -1 logs/overlap_ac.out)
fi
V=${D#DECISION }
echo "=== variant $V; retrieval for the other dev questions $(date -Is)"
$P -u option_retrieve.py --variant $V --qids logs/qids_dev500.txt --output logs/optret_${V}_dev.jsonl \
   --option-hits logs/optbr_g_dev.option_hits.jsonl || exit 1
cp $G logs/optbr_g_dev.jsonl
echo "=== E: salvage with per-option BookRAG passages $(date -Is)"
$P -u ../mmlu_rag2/salvage.py --combined --option-evidence --log logs/optbr_g_dev.jsonl --temperature 1.0 --resume
echo "=== V1: verifier p1 with passages $(date -Is)"
$P -u verify.py --log $G --hits logs/optret_${V}_dev.jsonl --prompt p1 --output logs/ver_p1_ev_dev.jsonl
echo "=== V0: verifier p1 without passages $(date -Is)"
$P -u verify.py --log $G --hits none --prompt p1 --output logs/ver_p1_noev_dev.jsonl
echo "=== report $(date -Is)"
$P verify_report.py V1=logs/ver_p1_ev_dev.jsonl V0=logs/ver_p1_noev_dev.jsonl | tee logs/report_v1.out
echo "=== end $(date -Is)"
