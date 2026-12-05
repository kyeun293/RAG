"""Stage 3: retrieval variants for D1 (evidence rate), on a fixed question set.

Usage (from base_taein/mmlu_rag2/):
    python retrieve_variants.py --qids logs/qids_low_cut3.txt --variant rtail

Every variant returns 5 passages per question from textbooks + wiki (B1 indexes, same
embedding model), written to logs/retr_<variant>.jsonl as {question_id, retrieved, query}:
- full:   whole prompt as query (B1; copied from the mmlu_improved B1-TW log).
- stem:   question text before the options.
- option: per-option queries "stem + option" (option_compare.py cache, top-2 per option);
          the 5 best-scoring distinct chunks over all options.
- rtail:  stem + the last --tail characters of the first truncated reasoning of the
          G log (low): the point where the model was still deliberating. No LLM call.
- nbr:    top-3 of full, each chunk widened with its neighbouring chunks in the same
          document (small-to-big; about the same text length as 7-8 chunks).
- hyde:   one reasoning-none call (T=0) writes a short background passage for the question
          without choosing an option; that passage is the query (costs one LLM call).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import analyze as A
from option_compare import option_hits, split_options
from run_gen import chat, config

HERE = os.path.dirname(os.path.abspath(__file__))
G_LOG = os.path.join(HERE, "logs", "g_re-low_vote_t10_dev.jsonl")
B1TW_LOG = os.path.join(os.path.dirname(HERE), "mmlu_improved", "logs", "b1tw_vote_t10_dev.jsonl")
K = 5
HYDE_SYSTEM = ("Write a short encyclopedia-style passage (about 120 words) with the background facts, "
               "definitions or rules needed to answer the exam question below. Do not say which option is correct.")


def retriever():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_b1"))
    from b1_retriever import B1Retriever
    return B1Retriever(["textbooks", "wiki"])


def search_many(r, queries, k):
    from build_index import embed_batch, normalize
    qv = normalize(embed_batch(queries, config.EMBED_QUERY_MODEL))
    out = []
    per = [[] for _ in queries]
    for ix in r.indexes.values():
        scores = np.asarray(ix.vectors @ qv.T)
        for j in range(len(queries)):
            col = scores[:, j]
            top = np.argpartition(-col, k)[:k]
            per[j] += [(float(col[i]), ix.kb, int(i)) for i in top]
    for j in range(len(queries)):
        best = sorted(per[j], key=lambda t: -t[0])[:k]
        out.append([hit(r, kb, i, s) for s, kb, i in best])
    return out


def hit(r, kb, i, score):
    doc, start, text = r.indexes[kb].chunks[i]
    return {"kb": kb, "chunk_id": i, "doc_id": doc, "char_start": start, "score": round(score, 4), "text": text}


def widen(r, h):
    """Chunk plus its neighbours in the same document (chunks are 500 chars, step 400)."""
    ix = r.indexes[h["kb"]]
    i, doc = h["chunk_id"], h["doc_id"]
    text = h["text"]
    if i > 0 and ix.chunks[i - 1][0] == doc:
        text = ix.chunks[i - 1][2][:400] + text
    if i + 1 < len(ix.chunks) and ix.chunks[i + 1][0] == doc:
        text = text + ix.chunks[i + 1][2][100:]
    return dict(h, text=text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qids", required=True)
    parser.add_argument("--variant", required=True, choices=["full", "stem", "option", "rtail", "nbr", "hyde"])
    parser.add_argument("--tail", type=int, default=1500)
    args = parser.parse_args()

    qids = open(args.qids).read().split()
    df = pd.read_csv(os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"), dtype={"question_id": str})
    prompts = dict(zip(df["question_id"], df["prompts"].astype(str)))
    full = {q: r["retrieved"] for q, r in A.load(B1TW_LOG).items() if q in qids}
    out = []
    if args.variant == "full":
        out = [(q, full[q], "whole prompt") for q in qids]
    elif args.variant == "option":
        hits = option_hits(qids, prompts, 2, os.path.splitext(G_LOG)[0] + ".option_hits.jsonl")
        for q in qids:
            pool = {}
            for c, hs in hits[q].items():
                for h in hs:
                    key = (h["kb"], h["chunk_id"])
                    if key not in pool or pool[key]["score"] < h["score"]:
                        pool[key] = dict(h, option=c)
            out.append((q, sorted(pool.values(), key=lambda h: -h["score"])[:K], "stem + option"))
    else:
        r = retriever()
        if args.variant == "nbr":
            out = [(q, [widen(r, h) for h in full[q][:3]], "whole prompt, top-3 widened") for q in qids]
        else:
            g = A.load(G_LOG)
            queries = []
            for q in qids:
                stem, _ = split_options(prompts[q])
                if args.variant == "stem":
                    queries.append(stem)
                elif args.variant == "rtail":
                    cut = [s for s in g[q]["samples"] if s["finish_reason"] == "length" and s.get("reasoning")]
                    tail = cut[0]["reasoning"][-args.tail:] if cut else ""
                    queries.append(f"{stem}\n{tail}")
                else:  # hyde
                    raw, *_ = chat([{"role": "system", "content": HYDE_SYSTEM},
                                    {"role": "user", "content": prompts[q]}], 0.0, "none")
                    queries.append(raw.strip())
            for n in range(0, len(qids), 10):
                for q, hs, qq in zip(qids[n:n + 10], search_many(r, queries[n:n + 10], K), queries[n:n + 10]):
                    out.append((q, hs, qq))
                print(f"{min(n + 10, len(qids))}/{len(qids)}", flush=True)
    path = os.path.join(HERE, "logs", f"retr_{args.variant}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for q, hs, qq in out:
            f.write(json.dumps({"question_id": q, "retrieved": hs, "query": qq}, ensure_ascii=False) + "\n")
    print(f"Saved {len(out)} to {path}")


if __name__ == "__main__":
    main()
