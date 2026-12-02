"""OpenStax BookRAG runner (same CLI/output format as taein_BookRAG/run.py).

    python run.py --input ../data/mmlu_pro_subset.csv --per-category 40 --mode bookrag
    python run.py ... --mode llm            # LLM only (no retrieval), reference point
    python run.py ... --mode no-formulator  # retrieval without the Formulator call

--mode:  bookrag (Formulator + retrieval + answer, 2 calls) | no-formulator (1 call) | llm (1 call)
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import config
from llm import CallBudget
from retrieve import BookRetriever, answer
from utils import DEFAULT_LETTER, extract_letter, format_response, option_letters


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../data/mmlu_pro_subset.csv")
    ap.add_argument("--output", default=None)
    ap.add_argument("--mode", default="bookrag", choices=["bookrag", "no-formulator", "llm", "arbiter", "verify", "routed"])
    ap.add_argument("--per-category", type=int, default=None,
                    help="stratified sample: first N questions per category (seeded shuffle)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reuse-llm", default=None,
                    help="arbiter: reuse step-1 (LLM-only) outputs from this jsonl log")
    ap.add_argument("--reuse-rag", default=None,
                    help="arbiter: reuse step-2/3 (BookRAG) outputs from this jsonl log")
    ap.add_argument("--verify-index", default=None,
                    help="verify: search this wiki_bookrag domain index dir in calls 4-5 instead of OpenStax")
    ap.add_argument("--verify-mix", action="store_true",
                    help="with --verify-index: verify search = 2 wiki + 2 OpenStax chunks per candidate")
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8")
    if args.per_category and "category" in df.columns:
        df = (df.sample(frac=1, random_state=args.seed).groupby("category", sort=False)
              .head(args.per_category).sort_index())
    if args.limit:
        df = df.head(args.limit)
    df = df.reset_index(drop=True)
    ids = (df["question_id"].astype(str).tolist() if "question_id" in df.columns
           else [f"row-{i:04d}" for i in range(1, len(df) + 1)])

    tag = os.path.splitext(os.path.basename(args.input))[0]
    output = args.output or os.path.join("results", f"resp_{tag}_{args.mode}.csv")
    log_path = os.path.join("logs", os.path.splitext(os.path.basename(output))[0] + ".jsonl")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    retriever = None if args.mode == "llm" else BookRetriever()
    if retriever:
        print(f"BookIndex: {len(retriever.ids)} chunks")
    verifier = retriever
    if args.verify_index:
        from wiki_kb import WikiSearch
        verifier = WikiSearch(args.verify_index)
        if args.verify_mix:
            from wiki_kb import MixedSearch
            verifier = MixedSearch(verifier, retriever)
        print(f"verify index: {args.verify_index} (mix={args.verify_mix})")

    done = {}
    if args.resume and os.path.exists(log_path):
        for line in open(log_path, encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in rec:
                done[rec["question_id"]] = rec
        print(f"Resuming: {len(done)} done")
    def load(path):
        return ({(r := json.loads(l))["question_id"]: r for l in open(path, encoding="utf-8")}
                if path else {})
    reuse_llm, reuse_rag = load(args.reuse_llm), load(args.reuse_rag)
    lock = threading.Lock()
    ckpt = open(log_path, "a" if args.resume else "w", encoding="utf-8")

    def work(item):
        qid, q = item
        if qid in done:
            return done[qid]["letter"], done[qid]
        t0 = time.time()
        letters = option_letters(q)
        budget = CallBudget()
        rec = {"question_id": qid, "mode": args.mode, "valid_letters": letters}
        try:
            if args.mode in ("arbiter", "verify") and qid in reuse_llm and qid in reuse_rag:
                # steps 1-3 taken from earlier runs of the same pipeline (same calls,
                # counted in the budget); only the judge call is made here
                rl, rr = reuse_llm[qid], reuse_rag[qid]
                budget.used = rl["llm_calls"] + rr["llm_calls"]
                a = extract_letter(rl.get("raw", ""), letters)
                b = extract_letter(rr.get("raw", ""), letters)
                trace = dict(rr.get("trace", {}), llm_letter=a, rag_letter=b, reused=True)
                if a == b or not (a and b):
                    raw = rr.get("raw", "") if b else rl.get("raw", "")
                elif args.mode == "verify":
                    from retrieve import verify_pair
                    raw, vt = verify_pair(verifier, q, letters, budget, rl["raw"], rr["raw"],
                                          a, b, trace.get("plan"))
                    trace.update(vt, judged=True)
                else:
                    from retrieve import judge
                    raw = judge(retriever, q, letters, budget, rl["raw"], rr["raw"],
                                [n["id"] for n in trace["nodes"]])
                    trace["judged"] = True
            else:
                raw, trace = answer(retriever, q, letters, budget, mode=args.mode)
            rec.update(trace=trace, raw=raw)
            letter = extract_letter(raw, letters)
            rec["parse_ok"] = letter is not None
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            letter = None
        rec["llm_calls"] = budget.used
        if letter is None:
            letter, rec["fallback"] = DEFAULT_LETTER, True
        rec["letter"] = letter
        rec["seconds"] = round(time.time() - t0, 2)
        with lock:
            ckpt.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ckpt.flush()
            flag = " (fallback)" if rec.get("fallback") else ""
            print(f"{qid}: ({letter}) calls={rec['llm_calls']}{flag}", flush=True)
        return letter, rec

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(work, zip(ids, df["prompts"].astype(str))))
    ckpt.close()
    with open(log_path, "w", encoding="utf-8") as f:
        for _, rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pd.DataFrame({"question_id": ids,
                  "responses": [format_response(l) for l, _ in results]}).to_csv(
        output, index=False, encoding="utf-8")
    calls = [r["llm_calls"] for _, r in results]
    print(f"Saved {len(results)} -> {output}; log: {log_path}")
    print(f"  LLM calls/question: max {max(calls)}, mean {sum(calls) / len(calls):.2f}; "
          f"fallbacks {sum(r.get('fallback', False) for _, r in results)}; "
          f"errors {sum('error' in r for _, r in results)}")
    if "answers" in df.columns:
        gold = df["answers"].astype(str).str.strip().tolist()
        ok = pd.Series([f"({l})" == g for (l, _), g in zip(results, gold)])
        print(f"  acc all: {100 * ok.mean():.1f}% ({len(ok)} q)")
        if "category" in df.columns:
            for s, grp in ok.groupby(df["category"].values):
                print(f"  acc {s:12s}: {100 * grp.mean():.1f}% ({len(grp)} q)")


if __name__ == "__main__":
    main()
