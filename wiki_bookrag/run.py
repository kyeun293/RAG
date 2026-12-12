"""Wikipedia-KB BookRAG runner (same CLI / output as the Ewha BookRAG run.py).

    python build_index.py --kb wiki_kb_full --out index/full           # once
    python run.py --input data/test_samples.csv --output responses.csv --index-root index/full
    python eval.py responses.csv data/test_samples.csv

Ablations:
    --mode llm_only            no retrieval, 1 call                      (reference: LLM only)
    --kg none                  chunks only (dense + BM25), no graph      (baseline RAG)
    --domain-mode all          no category: search every domain index
    --ewha-dir ../taein_BookRAG  route questions labelled "Ewha" to the regulation pipeline
Each question uses at most config.MAX_LLM_CALLS_PER_QUESTION (=5) Solar calls (enforced by
llm.CallBudget, recorded in the jsonl log).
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
from retrieve import WikiRetriever, answer
from utils import DEFAULT_LETTER, extract_letter, format_response, option_letters


def answer_one(retriever, question, args, ewha):
    letters = option_letters(question)
    budget = CallBudget()
    record = {"valid_letters": letters}
    try:
        raw, trace = answer(retriever, question, letters, budget, mode=args.mode,
                            domain_mode=args.domain_mode, ewha=ewha)
        record.update(trace=trace, raw=raw)
        letter = extract_letter(raw, letters)
        record["parse_ok"] = letter is not None
    except Exception as exc:                                  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"
        letter = None
    record["llm_calls"] = budget.used
    if letter is None:
        letter, record["fallback"] = DEFAULT_LETTER, True
    record["letter"] = letter
    return letter, record


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/test_samples.csv")
    ap.add_argument("--output", default="responses.csv")
    ap.add_argument("--index-root", default=config.INDEX_ROOT)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--log", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mode", default="rag", choices=["rag", "llm_only"])
    ap.add_argument("--kg", default="meta", choices=["meta", "none"])
    ap.add_argument("--domain-mode", default="llm", choices=["llm", "all"])
    ap.add_argument("--reasoning", default=config.REASONING_EFFORT,
                    help="reasoning_effort sent to Solar (e.g. none/low/medium/high); 'off' = omit")
    ap.add_argument("--formulator-reasoning", default=None, help="override for the formulator call (off = omit)")
    ap.add_argument("--answer-reasoning", default=None, help="override for the answer call (off = omit)")
    ap.add_argument("--truncation-retry", choices=["plain", "carry"], default=None)
    ap.add_argument("--reason-retry", type=int, choices=[0, 1], default=None,
                    help="1: a cut-off answer gets one more reasoning call continuing its analysis")
    ap.add_argument("--answer-concise", type=int, choices=[0, 1], default=None)
    ap.add_argument("--law-concise", type=int, choices=[0, 1], default=None)
    ap.add_argument("--vote", type=int, choices=[0, 1], default=None)
    ap.add_argument("--formulator-style", default=None, choices=["base", "rich", "rich2", "rich_dom"])
    ap.add_argument("--adaptive-extra", type=int, choices=[0, 1], default=None)
    ap.add_argument("--kb", default=None, choices=["wiki", "wiki+tb", "tb"], help="retrieval sources")
    ap.add_argument("--answer-mode", default=None, choices=["single", "adaptive"])
    ap.add_argument("--context-nodes", type=int, default=None, help="passages given to the answer call")
    ap.add_argument("--max-context-chars", type=int, default=None)
    ap.add_argument("--option-aware", type=int, choices=[0, 1], default=None,
                    help="1/0: also embed 'stem + option' queries")
    ap.add_argument("--min-score", type=float, default=None,
                    help="gate: best passage text score below this -> answer closed-book")
    ap.add_argument("--max-rag-chars", type=int, default=None,
                    help="prompts longer than this skip retrieval (closed-book, 1 call)")
    ap.add_argument("--rag-domains", nargs="+", default=None, metavar="DOMAIN",
                    help="use retrieval only for these predicted domains (e.g. Law); others answer closed-book")
    ap.add_argument("--other-policy", choices=["closed", "all"], default=None,
                    help="question labelled Other / no domain: closed-book (default) or search all domains")
    ap.add_argument("--answer-style", choices=["default", "verify"], default=None)
    ap.add_argument("--domain-source", choices=["formulator", "router"], default=None,
                    help="who picks the domains: formulator JSON (default) or domain_router.py scores")
    ap.add_argument("--domain-topk", type=int, default=None, help="with --domain-source router: domains searched")
    ap.add_argument("--domain-min-score", type=float, default=None,
                    help="router: extra domains need at least this score (0 = always search top-k)")
    ap.add_argument("--ewha-dir", default=None, help="path of taein_BookRAG (optional routing)")
    ap.add_argument("--ewha-kg", default="names")
    args = ap.parse_args()
    config.REASONING_EFFORT = None if args.reasoning in ("off", "") else args.reasoning
    if args.formulator_reasoning is not None:
        config.FORMULATOR_REASONING = args.formulator_reasoning
    if args.answer_reasoning is not None:
        config.ANSWER_REASONING = args.answer_reasoning
    if args.truncation_retry:
        config.TRUNCATION_RETRY = args.truncation_retry
    if args.reason_retry is not None:
        config.TRUNCATION_REASON_RETRY = bool(args.reason_retry)
    if args.answer_concise is not None:
        config.ANSWER_CONCISE = bool(args.answer_concise)
    if args.law_concise is not None:
        config.LAW_CONCISE = bool(args.law_concise)
    if args.vote is not None:
        config.TRUNCATION_VOTE = bool(args.vote)
    if args.adaptive_extra is not None:
        config.ADAPTIVE_EXTRA = bool(args.adaptive_extra)
    if args.kb:
        config.KB_SOURCES = args.kb
    if args.formulator_style:
        config.FORMULATOR_STYLE = args.formulator_style
    if args.answer_mode:
        config.ANSWER_MODE = args.answer_mode
    if args.context_nodes:
        config.CONTEXT_NODES = args.context_nodes
        config.MAX_CONTEXT_NODES = args.context_nodes
    if args.max_context_chars:
        config.MAX_CONTEXT_CHARS = args.max_context_chars
    if args.option_aware is not None:
        config.OPTION_AWARE = bool(args.option_aware)
    if args.min_score is not None:
        config.RAG_MIN_SCORE = args.min_score
    if args.max_rag_chars is not None:
        config.RAG_MAX_PROMPT_CHARS = args.max_rag_chars
    if args.rag_domains:
        config.RAG_DOMAINS = [d.strip().capitalize() for d in args.rag_domains]
    if args.other_policy:
        config.OTHER_POLICY = args.other_policy
    if args.domain_source:
        config.DOMAIN_SOURCE = args.domain_source
    if args.domain_topk:
        config.DOMAIN_TOPK = args.domain_topk
    if args.domain_min_score is not None:
        config.DOMAIN_MIN_SCORE = args.domain_min_score
    if args.answer_style:
        config.ANSWER_STYLE = args.answer_style

    df = pd.read_csv(args.input, encoding="utf-8")
    if args.limit:
        df = df.head(args.limit)
    ids = (df["question_id"].astype(str).tolist() if "question_id" in df.columns
           else [f"row-{i:04d}" for i in range(1, len(df) + 1)])

    retriever = WikiRetriever(args.index_root, kg_mode=args.kg) if args.mode == "rag" else None
    if retriever:
        print(f"domains available: {retriever.available}")
    ewha = None
    if args.ewha_dir:
        import ewha_bridge
        ewha = ewha_bridge.load(args.ewha_dir, kg_mode=args.ewha_kg)
        print("Ewha pipeline loaded")

    log_path = args.log or os.path.join(
        "logs", os.path.splitext(os.path.basename(args.output))[0] + ".jsonl")
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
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
    lock = threading.Lock()
    ckpt = open(log_path, "a" if args.resume else "w", encoding="utf-8")

    def work(item):
        qid, q = item
        if qid in done:
            return done[qid]["letter"], done[qid]
        t0 = time.time()
        letter, rec = answer_one(retriever, q, args, ewha)
        rec.update(question_id=qid, model=config.CHAT_MODEL, mode=args.mode, kg=args.kg,
                   domain_mode=args.domain_mode, seconds=round(time.time() - t0, 2))
        with lock:
            ckpt.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ckpt.flush()
            doms = (rec.get("trace") or {}).get("plan", {}).get("domains")
            flag = " (fallback)" if rec.get("fallback") else ""
            print(f"{qid}: ({letter}) calls={rec['llm_calls']} domains={doms}{flag}", flush=True)
        return letter, rec

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(work, zip(ids, df["prompts"].astype(str))))
    ckpt.close()
    with open(log_path, "w", encoding="utf-8") as f:
        for _, rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    responses = [format_response(letter) for letter, _ in results]
    assert len(responses) == len(df)
    pd.DataFrame({"question_id": ids, "responses": responses}).to_csv(
        args.output, index=False, encoding="utf-8")
    calls = [r["llm_calls"] for _, r in results]
    print(f"Saved {len(responses)} -> {args.output}; log: {log_path}")
    print(f"  LLM calls/question: max {max(calls)}, mean {sum(calls) / len(calls):.2f}; "
          f"fallbacks {sum(r.get('fallback', False) for _, r in results)}")
    if "answers" in df.columns:
        gold = df["answers"].astype(str).str.strip().tolist()
        ok = [f"({l})" == g for (l, _), g in zip(results, gold)]
        print(f"  acc all: {100 * sum(ok) / len(ok):.1f}% ({len(ok)} q)")
        gcol = "category" if "category" in df.columns else ("source" if "source" in df.columns else None)
        if gcol:
            for s_, grp in pd.Series(ok).groupby(df[gcol].values):
                print(f"  acc {s_:16s}: {100 * grp.mean():.1f}% ({len(grp)} q)")
    # category (domain) predictions vs the dataset's category/source column, if both exist
    gcol = "category" if "category" in df.columns else ("source" if "source" in df.columns else None)
    if gcol and args.mode == "rag":
        pred = [((r.get("trace") or {}).get("plan", {}).get("domains") or ["-"])[0].lower() for _, r in results]
        gold_cat = df[gcol].astype(str).str.lower().values
        print("  predicted domain vs dataset column:")
        print(pd.crosstab(pd.Series(gold_cat, name=gcol), pd.Series(pred, name="pred")).to_string())
        known = [(g, p_) for g, p_ in zip(gold_cat, pred) if g in {d.lower() for d in config.DOMAINS}]
        if known:
            print(f"  domain classification accuracy: {100 * sum(g == p_ for g, p_ in known) / len(known):.1f}% "
                  f"({len(known)} q)")


if __name__ == "__main__":
    main()
