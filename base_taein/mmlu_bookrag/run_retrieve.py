"""Formulator + BookRAG retrieval for each question -> a hits log for mmlu_rag2/run_gen.py.

    python run_retrieve.py --kbs textbooks wiki --split dev --output logs/retr_bookrag_tw_dev.jsonl

One LLM call per question (the Formulator); answers are made afterwards from the saved passages,
e.g. python ../mmlu_rag2/run_gen.py --hits-from logs/retr_bookrag_tw_dev.jsonl ... (its LLM calls
are counted there; the system total is 1 + those calls and must stay <= 5).
Each line: {question_id, plan, formulator_raw, llm_calls, retrieved: [...], trace, seconds}.
`retrieved` keeps the keys run_gen.py reads (kb, chunk_id, doc_id, char_start, score, text);
text = breadcrumb line + chunk text. Questions only: answers / categories are never read here.
"""
import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import bookrag_config as cfg
from bookrag_retriever import FORMULATOR_SYSTEM, BookRetriever

SPLIT_CSV = os.path.join(os.path.dirname(cfg.HERE), "mmlu_improved", "splits", "split.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(os.path.dirname(cfg.HERE), "data", "mmlu_pro_subset.csv"))
    ap.add_argument("--kbs", nargs="+", choices=cfg.KBS, required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--plans-from", default=None,
                    help="reuse the Formulator output of an earlier run_retrieve log (same questions; the "
                         "system still makes that 1 call per question, it is just not repeated here)")
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8", usecols=lambda c: c in ("question_id", "prompts"))
    if "question_id" not in df.columns:
        df["question_id"] = [f"row-{i:04d}" for i in range(1, len(df) + 1)]
    df["question_id"] = df["question_id"].astype(str)
    if args.split != "all":
        split = pd.read_csv(SPLIT_CSV, dtype=str)
        keep = set(split.loc[split["split"] == args.split, "question_id"])
        df = df[df["question_id"].isin(keep)].reset_index(drop=True)
        assert len(df) == len(keep)
    if args.limit:
        df = df.head(args.limit)

    retriever = BookRetriever(args.kbs)
    print(f"indexes: " + ", ".join(f"{ix.kb} {len(ix.chunks):,} chunks" for ix in retriever.indexes), flush=True)
    settings = {k: getattr(cfg, k) for k in ("TEXT_DENSE_WEIGHT", "DOMAIN_BOOST", "TREE_TOP", "SECTION_POOL",
                                               "DENSE_POOL", "GRAPH_POOL", "STRUCTURE_WEIGHT", "MAX_CHUNKS",
                                               "MAX_CHARS", "CHUNK_MAX_CHARS", "SECTION_MIN_CHARS")}
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cfg.HERE, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], cwd=cfg.HERE, capture_output=True,
                                text=True).stdout.strip())
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": commit, "dirty": dirty,
            "args": vars(args), "rows": len(df), "settings": settings,
            "formulator": {"model": cfg.b1.CHAT_MODEL, "reasoning_effort": "none", "temperature": 0,
                           "max_tokens": 512, "system": FORMULATOR_SYSTEM,
                           "system_sha256": hashlib.sha256(FORMULATOR_SYSTEM.encode()).hexdigest()},
            "index_meta": {ix.kb: ix.meta for ix in retriever.indexes}}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(os.path.splitext(args.output)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    done = {}
    if args.resume and os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "error" not in r:
                    done[r["question_id"]] = r
    plans = {}
    if args.plans_from:
        with open(args.plans_from, encoding="utf-8") as f:
            plans = {r["question_id"]: r for r in map(json.loads, f) if "error" not in r}
        assert all(q in plans for q in df["question_id"]), "--plans-from lacks some questions"
    lock = threading.Lock()
    out = open(args.output, "a" if args.resume else "w", encoding="utf-8")

    def work(item):
        qid, prompt = item
        if qid in done:
            return done[qid]
        t0 = time.time()
        rec = {"question_id": qid, "llm_calls": 0}
        try:
            rec["llm_calls"] = 1
            if qid in plans:
                plan, raw, attempts = plans[qid]["plan"], plans[qid]["formulator_raw"], 0
            else:
                plan, raw, attempts = retriever.formulate(prompt)
            hits, trace = retriever.retrieve(prompt, plan)
            rec.update(plan=plan, formulator_raw=raw, api_attempts=attempts, retrieved=hits, trace=trace)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = round(time.time() - t0, 2)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            kbs = "".join(h["kb"][0] for h in rec.get("retrieved", []))
            print(f"{qid}: {kbs} dom={rec.get('plan', {}).get('domain')} {rec['seconds']}s"
                  + (f" ERROR {rec['error']}" if "error" in rec else ""), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        recs = list(pool.map(work, zip(df["question_id"], df["prompts"].astype(str))))
    out.close()
    errors = sum("error" in r for r in recs)
    unparsed = sum(not r.get("plan", {}).get("parsed", False) for r in recs if "error" not in r)
    n_hits = [len(r.get("retrieved", [])) for r in recs]
    share = {}
    for r in recs:
        for h in r.get("retrieved", []):
            share[h["kb"]] = share.get(h["kb"], 0) + 1
    chars = [sum(len(h["text"]) for h in r.get("retrieved", [])) for r in recs]
    print(f"{len(recs)} questions; errors {errors}; formulator unparsed {unparsed}; "
          f"chunks/q mean {sum(n_hits) / len(recs):.2f}; context chars mean {sum(chars) / len(recs):.0f}; "
          f"kb share {share}")


if __name__ == "__main__":
    main()
