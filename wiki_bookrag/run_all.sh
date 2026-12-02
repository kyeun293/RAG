set -e
cd /Users/ashe/RAG/wiki_bookrag
set -a; . ../base_taein/.env; set +a
PY=/opt/anaconda3/bin/python
echo "STAGE build"
$PY -u build_index.py --kb wiki_kb_filtered --out index/filtered --domains History
$PY check_index.py --index index/filtered --kb wiki_kb_filtered --domains Law Philosophy Psychology Business History
echo "STAGE wikirag"
$PY -u run.py --input data/nonlaw.csv --output results_nonlaw_wiki.csv --log logs/nonlaw_wiki.jsonl --index-root index/filtered --rag-domains Law Philosophy Psychology Business History --workers 4 --resume | tail -20
cat logs/law_wiki.jsonl logs/nonlaw_wiki.jsonl > logs/full_wiki.jsonl
echo "STAGE verify"
cd ../base_taein/openstax_BookRAG
for c in business history philosophy psychology; do
  D=$(echo ${c:0:1} | tr a-z A-Z)${c:1}
  $PY -u run.py --mode verify --input ../../wiki_bookrag/data/$c.csv --workers 4 --reuse-llm logs/resp_mmlu_pro_full_llm.jsonl --reuse-rag ../../wiki_bookrag/logs/full_wiki.jsonl --verify-index ../../wiki_bookrag/index/filtered/$D --output results/resp_${c}_wikiverify.csv | tail -4
done
echo "STAGE done"
echo "STAGE mix"
for c in law business history philosophy psychology; do
  D=$(echo ${c:0:1} | tr a-z A-Z)${c:1}
  IN=../../wiki_bookrag/data/$c.csv; [ $c = law ] && IN=../../wiki_bookrag/data/law400.csv
  $PY -u run.py --mode verify --verify-mix --input $IN --workers 4 --reuse-llm logs/resp_mmlu_pro_full_llm.jsonl --reuse-rag ../../wiki_bookrag/logs/full_wiki.jsonl --verify-index ../../wiki_bookrag/index/filtered/$D --output results/resp_${c}_mixverify.csv | tail -4
done
echo "STAGE mixdone"
