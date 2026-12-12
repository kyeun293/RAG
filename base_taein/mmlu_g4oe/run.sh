#!/bin/bash
# G4 and G4oe (README): reasoning low x4 (T=1.0) + one combined salvage call, no front; max 5 calls.
#   full: samples 1-3 = ../mmlu_full_eval/logs/full/g.jsonl (the reasoning shared by G, G-min, Goe, E),
#         sample 4 new on the same 1,990 questions; salvage G4 (no passages) and G4oe (B1 per-option
#         passages, the Goe cache ../mmlu_full_eval/logs/full/g.option_hits.jsonl copied, no new retrieval).
#   dev:  ../mmlu_baselines/logs/g4_low_t10_dev.jsonl (existing dev G4: 12/05 G samples + 12/12 sample 4,
#         hard link, read only) + a new salvage with the dev Goe passages
#         (../mmlu_rag2/logs/g_re-low_vote_t10_dev.option_hits.jsonl copied) -> dev G4oe, paired with dev G4/Goe.
# The dev salvage runs while sample 4 is generated (long reasoning calls stay far below 100 RPM).
# Every stage is retried with --resume until complete, so the script can be started again.
#
#   setsid nohup bash run.sh > logs/run.out 2>&1 < /dev/null &
cd "$(dirname "$0")"
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
FE=../mmlu_full_eval; RAG2=../mmlu_rag2
IN=$FE/data/full_ts13.csv; QIDS=$FE/data/full_ts13_qids.txt
L=logs/full; LD=logs/dev; R=results/full
mkdir -p $L $LD $R
W_GEN=14; W_SALV=8; TRIES=4
ts() { date -Is; }
echo "=== start $(ts)  commit $(git rev-parse --short HEAD)"

retry() {
  local check="$1"; shift
  for i in $(seq 1 $TRIES); do
    [ $i -gt 1 ] && { echo "--- retry $i $(ts): $*"; sleep 90; }
    "$@" --resume
    $P $FE/check.py $check && return 0
  done
  return 1
}

[ -e $L/g4.option_hits.jsonl ] || cp $FE/logs/full/g.option_hits.jsonl $L/g4.option_hits.jsonl
[ -e $LD/g4.jsonl ] || ln ../mmlu_baselines/logs/g4_low_t10_dev.jsonl $LD/g4.jsonl
[ -e $LD/g4.option_hits.jsonl ] || cp $RAG2/logs/g_re-low_vote_t10_dev.option_hits.jsonl $LD/g4.option_hits.jsonl

echo "=== 1 full reasoning sample 4 (background) $(ts)"
( retry "records $L/g4_extra1.jsonl $QIDS" \
    $P -u $RAG2/run_gen.py --input $IN --split all --n 1 --temperature 1.0 --reasoning-effort low \
       --workers $W_GEN --output $R/g4_extra1.csv --log-dir $L
  echo "=== 1 end $(ts) exit $?" ) > $L/g4_extra1.gen.out 2>&1 &
GEN=$!

echo "=== 2 dev G4oe salvage $(ts)"
retry "salvage $LD/g4.jsonl $LD/g4.salvage_all_ev.jsonl" \
  $P -u $RAG2/salvage.py --combined --option-evidence --log $LD/g4.jsonl --temperature 1.0 --workers $W_SALV \
  >> $LD/salvage_G4oe.out 2>&1
echo "=== 2 end $(ts) exit $?"

echo "=== waiting for sample 4 $(ts)"
wait $GEN
tail -3 $L/g4_extra1.gen.out
$P $FE/check.py records $L/g4_extra1.jsonl $QIDS || { echo "=== sample 4 incomplete, stop $(ts)"; exit 1; }
$P merge.py $FE/logs/full/g.jsonl $L/g4_extra1.jsonl $L/g4.jsonl || exit 1

salv() {  # $1 = label, rest = salvage.py options
  local label=$1; shift
  local out=$L/g4.salvage_all
  case " $* " in *" --option-evidence "*) out=${out}_ev;; esac
  echo "=== 3 salvage $label $(ts)"
  retry "salvage $L/g4.jsonl $out.jsonl" \
    $P -u $FE/with_input.py $IN $RAG2/salvage.py --combined --log $L/g4.jsonl --temperature 1.0 --workers $W_SALV "$@" \
    >> $L/salvage_$label.out 2>&1
  echo "=== 3 salvage $label end $(ts) exit $?"
}
salv G4oe --option-evidence
salv G4

echo "=== 4 report $(ts)"
$P report.py | tee logs/report.out
echo "=== all done $(ts)"
