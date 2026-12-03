"""MMLU-Pro B1 (Naive RAG) runner. One LLM call per question.

Usage (from base_taein/mmlu_b1/):
    python run.py --kb textbooks --input ../data/mmlu_pro_subset.csv --output results/b1_t.csv --workers 8
    python run.py --kb wiki      --input ../data/mmlu_pro_subset.csv --output results/b1_w.csv --workers 8
    python run.py --kb both      --input ../data/mmlu_pro_subset.csv --output results/b1_tw.csv --workers 8
    python ../../eval.py results/b1_t.csv ../data/mmlu_pro_subset.csv

Per question: retrieve the global top-5 chunks for the whole prompt, then one
Solar Mini 4 call (temperature 0, reasoning_effort "none", max_tokens 4096) with
system = yeeun LLM_ONLY_SYSTEM + one passage sentence and
user = "Context:\\n[1] ...\\n\\n[2] ...\\n\\nQuestion:\\n{prompt}\\n\\nValid options: {letters}".
Answer parsing and the fallback letter come from base_taein/utils.py.

The log (logs/<output name>.jsonl) has one record per question in input order, and
logs/<output name>.meta.json records the settings, prompt and index builds used.
Interrupted or errored questions are re-run with --resume.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import openai
import pandas as pd

import config
from utils import DEFAULT_LETTER, extract_letter, format_response, option_letters  # base_taein

KB_CHOICES = {"textbooks": ["textbooks"], "wiki": ["wiki"], "both": ["textbooks", "wiki"]}
_RETRY = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
          openai.InternalServerError)


def build_messages(question, letters, hits):
    valid = ", ".join(letters)
    context = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    user = f"Context:\n{context}\n\nQuestion:\n{question}\n\nValid options: {valid}"
    return [{"role": "system", "content": config.SYSTEM_B1},
            {"role": "user", "content": user}]


def chat_with_retry(messages, record, max_attempts=6):
    """base_taein llm.chat() (whose client already retries 3 times), retried again on
    rate-limit / connection / 5xx errors. A retried request that never returned is not
    a new LLM invocation, so llm_calls stays 1; attempts are logged as api_attempts."""
    for attempt in range(max_attempts):
        record["api_attempts"] = attempt + 1
        try:
            return config.base_llm.chat(messages)
        except _RETRY:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)


def answer_one(question, retriever, k):
    """Returns (letter, record). Never raises: falls back to DEFAULT_LETTER."""
    letters = option_letters(question)
    record = {"valid_letters": letters, "llm_calls": 0}
    try:
        hits = retriever.search(question, k=k)
        record["retrieved"] = hits
        messages = build_messages(question, letters, hits)
        record["llm_calls"] += 1
        raw = chat_with_retry(messages, record)
        record["raw"] = raw
        letter = extract_letter(raw, letters)
        record["parse_ok"] = letter is not None
    except Exception as exc:  # API error, timeout, etc.
        record["error"] = f"{type(exc).__name__}: {exc}"
        letter = None
    if letter is None:
        letter = DEFAULT_LETTER
        record["fallback"] = True
    record["letter"] = letter
    return letter, record


def git_commit():
    try:
        out = subprocess.run(["git", "-C", config.HERE, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", config.HERE, "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:  # git missing: record nothing
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", choices=sorted(KB_CHOICES), required=True)
    parser.add_argument("--input", default=os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--log", default=None, help="jsonl log path")
    parser.add_argument("--workers", type=int, default=1, help="parallel questions")
    parser.add_argument("--resume", action="store_true",
                        help="skip questions already finished (without error) in the log")
    parser.add_argument("--textbooks-index", default=None, help="default: index/textbooks")
    parser.add_argument("--wiki-index", default=None, help="default: index/wiki")
    args = parser.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8")
    if args.limit:
        df = df.head(args.limit)
    if "question_id" in df.columns:
        ids = df["question_id"].astype(str).tolist()
    else:
        ids = [f"row-{i:04d}" for i in range(1, len(df) + 1)]

    from b1_retriever import B1Retriever
    retriever = B1Retriever(KB_CHOICES[args.kb],
                            {"textbooks": args.textbooks_index, "wiki": args.wiki_index})
    for kb, ix in retriever.indexes.items():
        print(f"index {kb}: {len(ix.chunks):,} chunks ({ix.dir})")

    log_path = args.log or os.path.join(
        "logs", os.path.splitext(os.path.basename(args.output))[0] + ".jsonl")
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": git_commit(),
            "args": vars(args), "input_rows": len(df), "chat_model": config.CHAT_MODEL,
            "max_tokens": config.MAX_TOKENS, "temperature": config.TEMPERATURE,
            "reasoning_effort": config.REASONING_EFFORT,
            "query_embed_model": config.EMBED_QUERY_MODEL, "top_k": args.k,
            "system_prompt": config.SYSTEM_B1,
            "system_prompt_sha256": hashlib.sha256(config.SYSTEM_B1.encode()).hexdigest(),
            "indexes": {kb: ix.meta for kb, ix in retriever.indexes.items()}}
    with open(os.path.splitext(log_path)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    done = {}
    if args.resume and os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # partially written last line
                if "error" not in rec and rec.get("kb") == args.kb:
                    done[rec["question_id"]] = rec
        print(f"Resuming: {len(done)} questions already done")
    lock = threading.Lock()
    ckpt = open(log_path, "a" if args.resume else "w", encoding="utf-8")

    def work(item):
        qid, question = item
        if qid in done:
            return done[qid]["letter"], done[qid]
        start = time.time()
        letter, record = answer_one(question, retriever, args.k)
        record = dict(question_id=qid, kb=args.kb, model=config.CHAT_MODEL, **record,
                      seconds=round(time.time() - start, 2))
        flag = " (fallback)" if record.get("fallback") else ""
        with lock:
            ckpt.write(json.dumps(record, ensure_ascii=False) + "\n")
            ckpt.flush()
            print(f"{qid}: ({letter}){flag}", flush=True)
        return letter, record

    items = list(zip(ids, df["prompts"].astype(str)))
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(work, items))      # map() keeps input order
    ckpt.close()

    gold = (df["answers"].astype(str).str.strip().tolist() if "answers" in df.columns else None)
    cats = df["category"].astype(str).tolist() if "category" in df.columns else None
    responses = []
    with open(log_path, "w", encoding="utf-8") as log:   # rewrite cleanly in input order
        for i, (letter, record) in enumerate(results):
            if gold is not None:                         # evaluation only, after answering
                record["gold"] = gold[i]
                record["correct"] = f"({letter})" == gold[i]
            if cats is not None:
                record["category"] = cats[i]
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            responses.append(format_response(letter))

    assert len(responses) == len(df), "one response per input row"
    pd.DataFrame({"question_id": ids, "responses": responses}).to_csv(
        args.output, index=False, encoding="utf-8")
    print(f"Saved {len(responses)} responses to {args.output}; log: {log_path}")

    recs = [r for _, r in results]
    calls = [r.get("llm_calls", 0) for r in recs]
    print(f"  LLM calls/question: max {max(calls)}, mean {sum(calls) / len(calls):.2f}; "
          f"fallbacks {sum(r.get('fallback', False) for r in recs)}; "
          f"errors {sum('error' in r for r in recs)}; "
          f"parse failures {sum(r.get('parse_ok') is False for r in recs)}; "
          f"max api_attempts {max(r.get('api_attempts', 0) for r in recs)}")
    hits = [h for r in recs for h in r.get("retrieved", [])]
    if hits:
        share = {kb: sum(h["kb"] == kb for h in hits) / len(hits) for kb in KB_CHOICES[args.kb]}
        print("  retrieved chunk share: " + ", ".join(f"{kb} {v * 100:.1f}%" for kb, v in share.items()))
    if gold is not None:
        groups = [("all", list(range(len(recs))))]
        if cats is not None:
            groups += [(c, [i for i, x in enumerate(cats) if x == c]) for c in sorted(set(cats))]
        for name, idx in groups:
            acc = sum(recs[i]["correct"] for i in idx) / len(idx)
            print(f"  acc {name:12s}: {acc * 100:5.1f}%  ({len(idx)} q)")


if __name__ == "__main__":
    main()
