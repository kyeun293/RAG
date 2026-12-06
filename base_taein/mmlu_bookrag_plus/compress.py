"""BookRAG + extractive context compression (no LLM call).

    python compress.py --retr logs/retr_hyde_tw_dev.jsonl --output logs/comp_hyde_tw_dev.jsonl

The passages of the retrieval `pool` (6 chunks / 7,000 chars) are split into sentences; each sentence
(solar-embedding-2-passage) is scored by its best cosine with the question prompt and the Formulator's
HyDE passage (solar-embedding-2-query). Sentences are taken best first until BUDGET characters, then
put back in passage order and sentence order under each passage's breadcrumb line.
Output: {question_id, retrieved} per question, read by ../mmlu_rag2/run_gen.py --hits-from.
Calls per question with G: Formulator 1 + reasoning 3 + combined salvage <= 1 = 5 (embeddings not counted).
"""
import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_bookrag"))
import bookrag_config as cfg                    # noqa: E402
from build_index import embed_batch, normalize  # noqa: E402  (mmlu_b1)

BUDGET = 1500          # characters of selected sentences per question (v2 context: 3,000 with breadcrumbs)
MIN_SENT = 20          # shorter pieces (headings, numbers) are not candidates
SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])|\n+")


def sentences(body):
    return [s.strip() for s in SPLIT_RE.split(body) if len(s.strip()) >= MIN_SENT]


def embed_all(texts, model):
    out = []
    for i in range(0, len(texts), cfg.b1.EMBED_BATCH):
        out.extend(embed_batch(texts[i:i + cfg.b1.EMBED_BATCH], model))
    return normalize(out)


def compress(prompt, hyde, pool, budget=BUDGET):
    cands = []                                  # (passage index, sentence index, text)
    for p, h in enumerate(pool):
        _, _, body = h["text"].partition("\n")
        cands += [(p, j, s) for j, s in enumerate(sentences(body))]
    if not cands:
        return [], 0
    sv = embed_all([c[2] for c in cands], cfg.b1.EMBED_PASSAGE_MODEL)
    qv = embed_all([prompt] + ([hyde] if hyde else []), cfg.b1.EMBED_QUERY_MODEL)
    score = (sv @ qv.T).max(axis=1)
    keep, size = [], 0
    for k in np.argsort(-score):
        n = len(cands[k][2])
        if keep and size + n > budget:
            continue
        keep.append(int(k))
        size += n
    out = []
    for p, h in enumerate(pool):
        mine = sorted((cands[k][1], cands[k][2]) for k in keep if cands[k][0] == p)
        if mine:
            head = h["text"].partition("\n")[0]
            out.append(dict(h, text=head + "\n" + " ... ".join(s for _, s in mine),
                            n_sent=len(mine), max_sim=round(float(max(score[k] for k in keep if cands[k][0] == p)), 4)))
    return out, len(cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retr", required=True, help="retrieve_plus.py log (uses `pool` and plan.passage)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=int, default=BUDGET, help="characters of selected sentences")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"),
                     usecols=["question_id", "prompts"], dtype={"question_id": str})
    prompts = dict(zip(df["question_id"], df["prompts"].astype(str)))
    retr = [r for r in map(json.loads, open(args.retr, encoding="utf-8"))]
    assert all("error" not in r for r in retr)
    lock = threading.Lock()

    def work(r):
        hits, n_cands = compress(prompts[r["question_id"]], r["plan"].get("passage", ""), r["pool"], args.budget)
        with lock:
            print(f"{r['question_id']}: {len(hits)} passages, {sum(h['n_sent'] for h in hits)}/{n_cands} sentences",
                  flush=True)
        return {"question_id": r["question_id"], "retrieved": hits, "n_candidates": n_cands}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        recs = list(ex.map(work, retr))
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n = len(recs)
    print(f"{n} questions; empty {sum(not r['retrieved'] for r in recs)}; passages/q "
          f"{sum(len(r['retrieved']) for r in recs) / n:.2f}; context chars/q "
          f"{sum(len(h['text']) for r in recs for h in r['retrieved']) / n:.0f}; sentences kept/q "
          f"{sum(h['n_sent'] for r in recs for h in r['retrieved']) / n:.1f} of {sum(r['n_candidates'] for r in recs) / n:.1f}")


if __name__ == "__main__":
    main()
