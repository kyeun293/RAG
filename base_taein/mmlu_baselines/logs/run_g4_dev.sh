#!/bin/bash
# G4 on dev 500: reasoning low x4 (T=1.0) + one combined salvage call (none, T=1.0), max 5 calls.
# Samples 1-3 are the existing G reasoning (mmlu_rag2 g_re-low_vote_t10_dev, 12/05, read only);
# only sample 4 and the salvage are new calls. No front call (5 + front would exceed the limit).
# Expected: about 500 reasoning calls (~20 min at 8 workers) + salvage for ~300-400 questions.
# Shares the chat rate limit (100 RPM) with any other run on the same key: start after the
# other session finishes, or lower WORKERS (e.g. WORKERS=4 logs/run_g4_dev.sh).
# Every step resumes (--resume), so the script can be started again after an interruption.
set -e
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
W=${WORKERS:-8}
R2=../mmlu_rag2
D=$(pwd)

echo "=== 1. reasoning sample 4 start $(date -Is)"
(cd $R2 && $P run_gen.py --split dev --n 1 --temperature 1.0 --reasoning-effort low --workers $W --resume \
   --output $D/results/g4_extra1_low_t10_dev.csv --log-dir $D/logs)
echo "=== 1. end $(date -Is)"

echo "=== 2. merge samples 1-3 + 4 $(date -Is)"
$P merge_g4.py

echo "=== 3. combined salvage start $(date -Is)"
(cd $R2 && $P salvage.py --combined --log $D/logs/g4_low_t10_dev.jsonl --temperature 1.0 --workers $W --resume)
echo "=== 3. end $(date -Is)"

echo "=== 4. analysis $(date -Is)"
$P analyze_g4.py | tee results/g4_dev.out
echo "=== done $(date -Is)"
