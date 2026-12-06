"""BookRAG + HyDE: the Formulator also writes a hypothetical background passage (HyDE) in the same
call, and that passage is one more retrieval query. Retrieval is otherwise BookRAG v2
(../mmlu_bookrag/bookrag_retriever.py, imported unchanged).

    python retrieve_plus.py --kbs textbooks wiki --split dev --output logs/retr_hyde_tw_dev.jsonl

One LLM call per question (Formulator with HyDE, reasoning none, T=0). The HyDE passage is used only
as a query; it is never shown to the answer calls.
Each line keeps two passage lists from the same scores:
  retrieved  v2 context (3 chunks / 3,000 chars), read by ../mmlu_rag2/run_gen.py --hits-from
  pool       wider list (6 chunks / 7,000 chars) for crag.py and compress.py
Questions only: answers / categories are never read here.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_bookrag"))

import bookrag_config as cfg                    # noqa: E402
import bookrag_retriever as br                  # noqa: E402

SPLIT_CSV = os.path.join(os.path.dirname(HERE), "mmlu_improved", "splits", "split.csv")
CONTEXT = {"MAX_CHUNKS": 3, "MAX_CHARS": 3000}  # = BookRAG v2
POOL = {"MAX_CHUNKS": 6, "MAX_CHARS": 7000}     # = BookRAG v1 context size

FORMULATOR_HYDE_SYSTEM = """You plan retrieval from a library of college textbooks and encyclopedia articles (law, psychology, business/economics/accounting/finance, philosophy, history). Do NOT answer the question. Output JSON only:
{"domain": one of "law" | "psychology" | "business" | "philosophy" | "history",
 "concepts": [up to 6 key terms, theories, people, cases or events an index would list],
 "queries": [up to 3 short search queries for the passages needed to decide between the options],
 "passage": "a short encyclopedia-style passage (about 120 words) with the background facts, definitions or rules needed to answer the question; do not say which option is correct"}"""
FORMULATOR_MAX_TOKENS = 768

# Per-thread settings: bookrag_retriever reads MAX_CHUNKS / MAX_CHARS from its module-level cfg,
# so the same scores can give the context list and the wider pool without re-embedding.
_local = threading.local()


class _ThreadCfg:
    def __getattr__(self, key):
        return getattr(_local, "over", {}).get(key, getattr(cfg, key))


br.cfg = _ThreadCfg()
_embed = br.embed_batch


def _embed_cached(texts, model):
    key = (tuple(texts), model)
    cache = getattr(_local, "embed", {})
    if key not in cache:
        cache = {key: _embed(texts, model)}     # keep only the current question's queries
        _local.embed = cache
    return cache[key]


br.embed_batch = _embed_cached


def formulate(prompt):
    raw, attempts = br.chat_json([{"role": "system", "content": FORMULATOR_HYDE_SYSTEM},
                                  {"role": "user", "content": prompt[:6000]}], max_tokens=FORMULATOR_MAX_TOKENS)
    plan = br.parse_plan(raw)
    try:
        passage = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M)).get("passage")
    except (json.JSONDecodeError, AttributeError):
        passage = None
    plan["passage"] = str(passage).strip() if passage else ""
    return plan, raw, attempts


def retrieve(retriever, prompt, plan):
    """Both lists from the same embeddings; the HyDE passage is appended to the Formulator queries."""
    p = dict(plan, queries=plan["queries"] + ([plan["passage"]] if plan["passage"] else []))
    out = {}
    for name, over in (("retrieved", CONTEXT), ("pool", POOL)):
        _local.over = over
        out[name], trace = retriever.retrieve(prompt, p)
    _local.over = {}
    return out["retrieved"], out["pool"], trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"))
    ap.add_argument("--kbs", nargs="+", choices=cfg.KBS, required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--plans-from", default=None,
                    help="reuse the Formulator plans of a ../mmlu_bookrag run_retrieve log (no HyDE passage); "
                         "the system still makes that 1 call per question")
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

    retriever = br.BookRetriever(args.kbs)
    print("indexes: " + ", ".join(f"{ix.kb} {len(ix.chunks):,} chunks" for ix in retriever.indexes), flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", ".", "../mmlu_bookrag/bookrag_retriever.py"],
                                cwd=HERE, capture_output=True, text=True).stdout.strip())
    settings = {k: getattr(cfg, k) for k in ("TEXT_DENSE_WEIGHT", "DOMAIN_BOOST", "TREE_TOP", "SECTION_POOL",
                                               "DENSE_POOL", "GRAPH_POOL", "STRUCTURE_WEIGHT")}
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": commit, "dirty": dirty,
            "args": vars(args), "rows": len(df), "settings": settings, "context": CONTEXT, "pool": POOL,
            "formulator": ("plans reused from " + args.plans_from) if args.plans_from else {"model": cfg.b1.CHAT_MODEL, "reasoning_effort": "none", "temperature": 0,
                           "max_tokens": FORMULATOR_MAX_TOKENS, "system": FORMULATOR_HYDE_SYSTEM,
                           "system_sha256": hashlib.sha256(FORMULATOR_HYDE_SYSTEM.encode()).hexdigest()},
            "index_meta": {ix.kb: ix.meta for ix in retriever.indexes}}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(os.path.splitext(args.output)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    done = {}
    if args.resume and os.path.exists(args.output):
        for r in map(json.loads, open(args.output, encoding="utf-8")):
            if "error" not in r:
                done[r["question_id"]] = r
    plans = {}
    if args.plans_from:
        plans = {r["question_id"]: r for r in map(json.loads, open(args.plans_from, encoding="utf-8")) if "error" not in r}
        assert all(q in plans for q in df["question_id"]), "--plans-from lacks some questions"
    lock = threading.Lock()
    out = open(args.output, "a" if args.resume else "w", encoding="utf-8")

    def work(item):
        qid, prompt = item
        if qid in done:
            return done[qid]
        t0 = time.time()
        rec = {"question_id": qid, "llm_calls": 1}
        try:
            if qid in plans:
                plan, raw, attempts = dict(plans[qid]["plan"], passage=""), plans[qid]["formulator_raw"], 0
            else:
                plan, raw, attempts = formulate(prompt)
            hits, pool, trace = retrieve(retriever, prompt, plan)
            rec.update(plan=plan, formulator_raw=raw, api_attempts=attempts, retrieved=hits, pool=pool, trace=trace)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = round(time.time() - t0, 2)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{qid}: {''.join(h['kb'][0] for h in rec.get('retrieved', []))} "
                  f"hyde={len(rec.get('plan', {}).get('passage', ''))}ch {rec['seconds']}s"
                  + (f" ERROR {rec['error']}" if "error" in rec else ""), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        recs = list(pool.map(work, zip(df["question_id"], df["prompts"].astype(str))))
    out.close()
    ok = [r for r in recs if "error" not in r]
    no_hyde = sum(not r["plan"]["passage"] for r in ok)
    share = {}
    for r in ok:
        for h in r["retrieved"]:
            share[h["kb"]] = share.get(h["kb"], 0) + 1
    print(f"{len(recs)} questions; errors {len(recs) - len(ok)}; formulator unparsed "
          f"{sum(not r['plan']['parsed'] for r in ok)}; no HyDE passage {no_hyde}; "
          f"context chunks/q {sum(len(r['retrieved']) for r in ok) / max(1, len(ok)):.2f}, "
          f"chars {sum(len(h['text']) for r in ok for h in r['retrieved']) / max(1, len(ok)):.0f}; "
          f"pool chunks/q {sum(len(r['pool']) for r in ok) / max(1, len(ok)):.2f}; kb share {share}")


if __name__ == "__main__":
    main()
