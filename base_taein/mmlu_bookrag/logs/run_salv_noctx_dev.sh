#!/bin/bash
# 12/06: BookRAG-TW + G with the passages only in the 3 reasoning calls, not in the combined salvage
# call. Copies of the v1/v2 reasoning logs without "retrieved" (salvage.py then builds B0 messages);
# reasoning samples are reused, only the salvage call is new. Calls per question unchanged (max 5).
cd "$(dirname "$0")/.."
set -a; . /home/airlab/nlp_rag_project/.env; set +a
P=/home/airlab/nlp_rag_project/.venv/bin/python
R=../mmlu_rag2
for v in tw tw_v2; do
  src=logs/bookrag_${v}_re-low_vote_t10_dev.jsonl
  dst=logs/bookrag_${v}_re-low_salvnoctx_dev.jsonl
  $P -c "import json,sys
with open('$dst','w') as o:
    for l in open('$src'):
        r=json.loads(l); r.pop('retrieved',None); o.write(json.dumps(r,ensure_ascii=False)+'\n')"
  echo "=== salvage $v $(date -Is)"
  $P -u $R/salvage.py --combined --log $dst --temperature 1.0 --workers 6 --resume | grep -v "^mmlupro-"
  $P $R/analyze.py $dst
done
echo "=== end $(date -Is)"
