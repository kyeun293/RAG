#!/bin/bash
# README 3.4: combined salvage for each reasoning-effort mix, then paired comparison with G.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
for m in M1 M2 S1 S2 D1 D2; do
  echo "=== salvage $m $(date -Is)"
  $P -u ../mmlu_rag2/salvage.py --combined --log logs/mix_${m}_dev.jsonl --temperature 1.0 --resume
done
L=../mmlu_rag2/logs/g_re-low_vote_t10_dev
$P ../mmlu_bookrag_plus/compare_runs.py G=$L.jsonl "Grerun=$L.jsonl:$L.salvage_all_rerun.jsonl" \
   "Gmin=$L.jsonl:$L.salvage_all_eff-minimal.jsonl" \
   M1=logs/mix_M1_dev.jsonl M2=logs/mix_M2_dev.jsonl S1=logs/mix_S1_dev.jsonl S2=logs/mix_S2_dev.jsonl \
   D1=logs/mix_D1_dev.jsonl D2=logs/mix_D2_dev.jsonl | tee logs/compare_mix.out
echo "=== end $(date -Is)"
