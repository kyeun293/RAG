#!/bin/bash
# Full evaluation of G, G-min, Goe, E (README). Low-overlap schedule:
#   1 front v5 alone (short calls)          -> logs/$NAME/front.jsonl
#   2 G reasoning (low, T=1.0, 3 samples)   -> logs/$NAME/g.jsonl, in the background, while the
#     embedding-only retrievals run one after the other: B1 per-option (Goe), BookRAG per-option (E)
#   3 salvage calls one at a time: G, Goe, E, G-min
#   4 report.py
# Every stage is retried with --resume (only failed questions are called again) until complete or
# out of tries; a stage that stays incomplete skips only the stages that depend on it.
#
#   setsid nohup bash run_full.sh full  > logs/run_full.out  2>&1 < /dev/null &
#   setsid nohup bash run_full.sh smoke > logs/run_smoke.out 2>&1 < /dev/null &
NAME=${1:-full}
cd "$(dirname "$0")"
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
IN=data/$NAME.csv; [ "$NAME" = full ] && IN=data/full_ts13.csv
QIDS=${IN%.csv}_qids.txt
L=logs/$NAME; R=results/$NAME
mkdir -p $L $R
W_FRONT=5; W_GEN=14; W_SALV=8; W_RET=4; TRIES=4
RAG2=../mmlu_rag2; C4=../mmlu_bookrag_c4
ts() { date -Is; }
echo "=== $NAME start $(ts)  input $IN ($(wc -l < $QIDS) questions)  commit $(git rev-parse --short HEAD)"

# run "$@" --resume until CHECK passes (CHECK is a check.py argument string). --resume keeps finished
# questions, so the whole script can also be started again after an interruption.
retry() {
  local check="$1"; shift
  for i in $(seq 1 $TRIES); do
    [ $i -gt 1 ] && { echo "--- retry $i $(ts): $*"; sleep 90; }
    "$@" --resume
    $P check.py $check && return 0
  done
  return 1
}

echo "=== 1 front $(ts)"
retry "records $L/front.jsonl $QIDS" \
  $P -u $C4/front.py --input $IN --split all --output $L/front.jsonl --workers $W_FRONT
FRONT_OK=$?

echo "=== 2 G reasoning (background) $(ts)"
( retry "records $L/g.jsonl $QIDS" \
    $P -u $RAG2/run_gen.py --input $IN --split all --n 3 --temperature 1.0 --reasoning-effort low \
       --workers $W_GEN --output $R/g.csv --log-dir $L
  echo "=== 2 G reasoning end $(ts) exit $?" ) > $L/g.gen.out 2>&1 &
GEN=$!

echo "=== 2a B1 per-option retrieval $(ts)"
for i in $(seq 1 $TRIES); do
  $P -u b1_option_hits.py $IN $L/g.option_hits.jsonl > $L/b1_option_hits.out 2>&1 && break
  echo "--- B1 retrieval try $i failed: $(tail -1 $L/b1_option_hits.out)"; sleep 60
done
$P check.py hits $L/g.option_hits.jsonl $QIDS; B1_OK=$?
echo "=== 2a end $(ts)"

E_OK=1
if [ $FRONT_OK -eq 0 ]; then
  echo "=== 2b BookRAG per-option retrieval (variant a, front v5 plans) $(ts)"
  for i in $(seq 1 $TRIES); do
    $P -u with_input.py $IN $C4/option_retrieve.py --variant a --qids $QIDS --plans $L/front.jsonl \
       --output $L/optret_a.jsonl --option-hits $L/e_g.option_hits.jsonl --workers $W_RET > $L/optret_a.out 2>&1 && break
    echo "--- BookRAG retrieval try $i failed: $(tail -1 $L/optret_a.out)"; sleep 60
  done
  $P check.py hits $L/e_g.option_hits.jsonl $QIDS; E_OK=$?
  echo "=== 2b end $(ts)"
else
  echo "=== 2b skipped: front incomplete"
fi

echo "=== waiting for G reasoning $(ts)"
wait $GEN
tail -3 $L/g.gen.out
$P check.py records $L/g.jsonl $QIDS || { echo "=== G reasoning incomplete, stop $(ts)"; exit 1; }

salv() {  # $1 = label, $2 = log, rest = salvage.py options
  local label=$1 log=$2; shift 2
  local out=${log%.jsonl}.salvage_all
  case " $* " in *" --option-evidence "*) out=${out}_ev;; esac
  case " $* " in *" --tag _eff-minimal "*) out=${out}_eff-minimal;; esac
  echo "=== 3 salvage $label $(ts)"
  retry "salvage $log $out.jsonl" \
    $P -u with_input.py $IN $RAG2/salvage.py --combined --log $log --temperature 1.0 --workers $W_SALV "$@" \
    >> $L/salvage_$label.out 2>&1
  echo "=== 3 salvage $label end $(ts) exit $?"
}

salv G $L/g.jsonl
if [ $B1_OK -eq 0 ]; then salv Goe $L/g.jsonl --option-evidence; else echo "=== Goe skipped: B1 hits incomplete"; fi
if [ $E_OK -eq 0 ]; then
  cp $L/g.jsonl $L/e_g.jsonl
  salv E $L/e_g.jsonl --option-evidence
else
  echo "=== E skipped: BookRAG hits incomplete"
fi
salv G-min $L/g.jsonl --effort minimal --tag _eff-minimal

echo "=== 4 report $(ts)"
$P report.py $L --input $IN --out $R | tee $L/report.out
echo "=== $NAME all done $(ts)"
