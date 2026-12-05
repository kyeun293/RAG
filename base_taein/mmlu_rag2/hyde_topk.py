"""D1 at larger k: top-20 for the saved HyDE queries, split into rank groups of 5 for evidence.py.

Usage (from base_taein/mmlu_rag2/; see logs/run_d1_hyde_k20.sh):
    python hyde_topk.py

Reads the HyDE queries of logs/retr_hyde_cut3.jsonl (no new HyDE call), embeds them again
and retrieves top-20 from textbooks + wiki. Writes logs/retr_hyde_k20_cut3.jsonl and one file per
rank group (r1-5, r6-10, r11-15, r16-20), so that each judge call sees 5 passages as at k=5.
Query embeddings are not exactly reproducible, so top-5 can differ from the saved file (prints the count).
"""
import json
import os

from retrieve_variants import retriever, search_many

HERE = os.path.dirname(os.path.abspath(__file__))
K = 20


def main():
    logs = os.path.join(HERE, "logs")
    recs = [json.loads(l) for l in open(os.path.join(logs, "retr_hyde_cut3.jsonl"), encoding="utf-8")]
    qids, queries = [x["question_id"] for x in recs], [x["query"] for x in recs]
    r = retriever()
    hits = []
    for n in range(0, len(qids), 10):
        hits += search_many(r, queries[n:n + 10], K)
    key = lambda hs: [(h["kb"], h["chunk_id"]) for h in hs]
    same = sum(key(hs[:5]) == key(x["retrieved"]) for hs, x in zip(hits, recs))
    print(f"top-5 identical to saved: {same}/{len(recs)}")
    with open(os.path.join(logs, "retr_hyde_k20_cut3.jsonl"), "w", encoding="utf-8") as f:
        for q, hs, qq in zip(qids, hits, queries):
            f.write(json.dumps({"question_id": q, "retrieved": hs, "query": qq}, ensure_ascii=False) + "\n")
    for g in range(0, K, 5):
        with open(os.path.join(logs, f"retr_hyde_k20_cut3_r{g + 1}-{g + 5}.jsonl"), "w", encoding="utf-8") as f:
            for q, hs in zip(qids, hits):
                f.write(json.dumps({"question_id": q, "retrieved": hs[g:g + 5]}, ensure_ascii=False) + "\n")
    print("saved")


if __name__ == "__main__":
    main()
