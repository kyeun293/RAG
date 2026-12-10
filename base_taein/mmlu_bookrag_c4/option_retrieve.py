"""Per-option BookRAG retrieval (README section 3.1). No LLM call.

    python option_retrieve.py --variant a --qids logs/qids_anycut_dev.txt --output logs/optret_a_dev.jsonl

For every option of a question, BookRAG-TW v2 retrieval (../mmlu_bookrag/bookrag_retriever.py, unchanged)
is run with prompt = stem + that one option and the front v5 plan with `queries` emptied (the prompt is the
option query). Variant a keeps the plan's concepts, variant c drops them (domain only).
All query texts of a question are embedded in one request before retrieval (the retriever's embed_batch
is replaced here by a lookup into that batch; same model, same vectors).

Output line: {question_id, variant, plan, hits: {letter: [retrieved chunks, at most MAX_CHUNKS]}, traces}.
--option-hits F also writes F in the format of ../mmlu_rag2/option_compare.py (top --k per option), which
../mmlu_rag2/salvage.py --option-evidence reads. Questions only: answers / categories are never read.
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_bookrag"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_rag2"))
import bookrag_config as cfg              # noqa: E402
import bookrag_retriever                  # noqa: E402  (not modified)
from bookrag_retriever import BookRetriever  # noqa: E402
from option_compare import split_options  # noqa: E402

_real_embed = bookrag_retriever.embed_batch
_cache, _lock = {}, threading.Lock()


def _cached_embed(texts, model):
    with _lock:
        missing = [t for t in texts if (model, t) not in _cache]
    if missing:                                   # not expected: every text is batched in advance
        for t, v in zip(missing, _real_embed(missing, model)):
            with _lock:
                _cache[(model, t)] = v
    with _lock:
        return [_cache[(model, t)] for t in texts]


bookrag_retriever.embed_batch = _cached_embed


def option_jobs(prompt, plan, variant):
    stem, opts = split_options(prompt)
    concepts = plan.get("concepts", []) if variant == "a" else []
    sub = {"domain": plan.get("domain"), "concepts": concepts, "queries": []}
    return {c: (f"{stem}\n({c}) {text}", sub) for c, text in opts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["a", "c"], required=True)
    ap.add_argument("--qids", required=True, help="file with one question_id per line")
    ap.add_argument("--plans", default=os.path.join(HERE, "logs", "front_v5_run1_dev.jsonl"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--option-hits", default=None)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    qids = [q.strip() for q in open(args.qids, encoding="utf-8") if q.strip()]
    df = pd.read_csv(os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"),
                     usecols=["question_id", "prompts"], dtype={"question_id": str})
    prompts = dict(zip(df["question_id"], df["prompts"].astype(str)))
    plans = {r["question_id"]: r["plan"] for r in map(json.loads, open(args.plans, encoding="utf-8"))}
    assert all(q in plans and q in prompts for q in qids)

    done = {}
    if os.path.exists(args.output):
        done = {r["question_id"]: r for r in map(json.loads, open(args.output, encoding="utf-8"))
                if "error" not in r}
    todo = [q for q in qids if q not in done]
    print(f"{len(todo)} questions to retrieve ({len(done)} done), variant {args.variant}", flush=True)
    retriever = BookRetriever(["textbooks", "wiki"])
    model = cfg.b1.EMBED_QUERY_MODEL
    out = open(args.output, "a", encoding="utf-8")
    wlock = threading.Lock()

    def work(q):
        t0 = time.time()
        rec = {"question_id": q, "variant": args.variant, "plan": plans[q]}
        try:
            jobs = option_jobs(prompts[q], plans[q], args.variant)
            texts = sorted({p for p, _ in jobs.values()} | {", ".join(s["concepts"]) for _, s in jobs.values()
                                                             if s["concepts"]})
            for t, v in zip(texts, _real_embed(texts, model)):
                with _lock:
                    _cache[(model, t)] = v
            hits, traces = {}, {}
            for c, (p, sub) in jobs.items():
                hits[c], traces[c] = retriever.retrieve(p, sub)
            rec.update(hits=hits, traces=traces)
            with _lock:
                for t in texts:
                    _cache.pop((model, t), None)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = round(time.time() - t0, 2)
        with wlock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{q}: {len(rec.get('hits', {}))} options {rec['seconds']}s"
                  + (f" ERROR {rec['error']}" if "error" in rec else ""), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))
    out.close()

    recs = {r["question_id"]: r for r in map(json.loads, open(args.output, encoding="utf-8")) if "error" not in r}
    missing = [q for q in qids if q not in recs]
    print(f"done: {len(recs)} records, missing/errors {len(missing)}", flush=True)
    if args.option_hits and not missing:
        with open(args.option_hits, "w", encoding="utf-8") as f:
            for q in qids:
                f.write(json.dumps({"question_id": q, "hits": {c: h[:args.k] for c, h in recs[q]["hits"].items()}},
                                   ensure_ascii=False) + "\n")
        print(f"option hits (top {args.k}) -> {args.option_hits}", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
