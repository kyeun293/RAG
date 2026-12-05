#!/bin/bash
# Stage 1 overnight (12/04): B0 3-vote on dev, T=1.0, reasoning_effort minimal -> medium -> high -> low.
# Smoke test (8 q): minimal 0/24 truncated; low/medium/high 10-12/24 truncated at max_tokens 4096.
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
for E in minimal medium high low; do
  echo "=== effort=$E start $(date -Is)"
  $P run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort "$E" --workers 8 --resume \
     --output results/g_re-${E}_vote_t10_dev.csv
  echo "=== effort=$E end $(date -Is) exit $?"
done
