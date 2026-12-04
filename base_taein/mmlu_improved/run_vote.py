"""Majority vote (self-consistency) over N answer calls, with or without retrieval.

Usage (from base_taein/mmlu_improved/):
    python run_vote.py --mode llm --split dev --n 3 --temperature 0.7 --output results/b0_vote_t07_dev.csv
    python run_vote.py --mode rag --kb both --split dev --n 3 --temperature 0.7 --output results/b1tw_vote_t07_dev.csv

--mode llm: B0 prompt (yeeun LLM_ONLY_SYSTEM, user "Question:\\n{prompt}\\n\\nValid options: {letters}").
--mode rag: B1 prompt and retrieval (mmlu_b1 config.SYSTEM_B1, build_messages, B1Retriever).
--query full embeds the whole prompt (B1); --query stem embeds only the text before the
first option line "(A)". The answer messages always contain the whole prompt.
Retrieval runs once per question and the same messages are sent N times. Every call
uses solar-mini4, reasoning_effort "none", max_tokens 4096 and --temperature.

Vote: the most frequent parsed letter; ties go to the tied letter that appeared first.
Samples that cannot be parsed do not vote; if none parse, DEFAULT_LETTER (fallback).
--early-stop skips the remaining calls once a letter has a strict majority of N (for
N=3: the first two agree), which never changes the vote. Dev runs keep it off so
every sample is logged for offline analysis.

The log (logs/<output name>.jsonl) has one record per question in input order with all
samples; `letter` is the vote. --resume re-runs only questions without a full record.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import openai
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B1_DIR = os.path.join(os.path.dirname(HERE), "mmlu_b1")
sys.path.insert(0, B1_DIR)

import config                                    # noqa: E402  (mmlu_b1; adds base_taein to sys.path)
from run import KB_CHOICES, build_messages, git_commit  # noqa: E402  (mmlu_b1/run.py)
from utils import DEFAULT_LETTER, extract_letter, format_response, option_letters  # noqa: E402

SPLIT_CSV = os.path.join(HERE, "splits", "split.csv")
MAX_LLM_CALLS = 5           # assignment limit per question (whole system)
_RETRY = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
          openai.InternalServerError)


def llm_messages(question, letters):
    """B0 prompt: identical to yeeun openstax_BookRAG retrieve.py (--mode llm)."""
    return [{"role": "system", "content": config.LLM_ONLY_SYSTEM},
            {"role": "user", "content": f"Question:\n{question}\n\nValid options: {', '.join(letters)}"}]


def search_query(question, how):
    """Retrieval query: the whole prompt, or the stem before the first "\n(A)" option line."""
    if how == "stem":
        cut = question.find("\n(A)")
        if cut > 0:
            return question[:cut].strip()
    return question


def chat_with_retry(messages, temperature, max_attempts=6):
    """base_taein llm.chat() with a temperature, retried on rate-limit / connection /
    5xx errors. Returns (text, attempts); a retried request is one LLM invocation."""
    for attempt in range(max_attempts):
        try:
            return config.base_llm.chat(messages, temperature=temperature), attempt + 1
        except _RETRY:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)


def vote(letters):
    """Majority letter among parsed samples (None = unparsed). Ties: first to appear."""
    parsed = [x for x in letters if x is not None]
    if not parsed:
        return None
    counts = Counter(parsed)
    top = max(counts.values())
    return next(x for x in parsed if counts[x] == top)


def decided(letters, n):
    """True once some letter has a strict majority of n (the vote cannot change)."""
    counts = Counter(x for x in letters if x is not None)
    return bool(counts) and max(counts.values()) * 2 > n


def answer_one(question, retriever, args):
    """Returns (letter, record). Never raises: falls back to DEFAULT_LETTER."""
    letters = option_letters(question)
    record = {"valid_letters": letters, "llm_calls": 0, "samples": []}
    try:
        if args.mode == "rag":
            hits = retriever.search(search_query(question, args.query), k=args.k)
            record["retrieved"] = hits
            messages = build_messages(question, letters, hits)
        else:
            messages = llm_messages(question, letters)
        for _ in range(args.n):
            if args.early_stop and decided([s["letter"] for s in record["samples"]], args.n):
                break
            assert record["llm_calls"] < MAX_LLM_CALLS
            record["llm_calls"] += 1
            raw, attempts = chat_with_retry(messages, args.temperature)
            record["samples"].append({"raw": raw, "letter": extract_letter(raw, letters),
                                      "api_attempts": attempts})
    except Exception as exc:  # API error, timeout, etc.
        record["error"] = f"{type(exc).__name__}: {exc}"
    letter = vote([s["letter"] for s in record["samples"]])
    record["parse_failures"] = sum(s["letter"] is None for s in record["samples"])
    if letter is None:
        letter = DEFAULT_LETTER
        record["fallback"] = True
    record["letter"] = letter
    return letter, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["llm", "rag"], required=True)
    parser.add_argument("--kb", choices=sorted(KB_CHOICES), default="both", help="--mode rag only")
    parser.add_argument("--input", default=os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"))
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all",
                        help="filter by splits/split.csv (question_id); 'all' keeps every row")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=3, help="answer calls per question")
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--query", choices=["full", "stem"], default="full",
                        help="--mode rag only: retrieval query (whole prompt or stem without options)")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--log", default=None, help="jsonl log path")
    parser.add_argument("--workers", type=int, default=4, help="parallel questions")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert 1 <= args.n <= MAX_LLM_CALLS, "assignment limit: at most 5 LLM calls per question"

    df = pd.read_csv(args.input, encoding="utf-8")
    if "question_id" in df.columns:
        df["question_id"] = df["question_id"].astype(str)
    else:
        df["question_id"] = [f"row-{i:04d}" for i in range(1, len(df) + 1)]
    if args.split != "all":
        split = pd.read_csv(SPLIT_CSV, dtype=str)
        keep = set(split.loc[split["split"] == args.split, "question_id"])
        df = df[df["question_id"].isin(keep)].reset_index(drop=True)
        assert len(df) == len(keep), "split ids missing from input"
    if args.limit:
        df = df.head(args.limit)
    ids = df["question_id"].tolist()

    retriever = None
    if args.mode == "rag":
        from b1_retriever import B1Retriever
        retriever = B1Retriever(KB_CHOICES[args.kb])
        for kb, ix in retriever.indexes.items():
            print(f"index {kb}: {len(ix.chunks):,} chunks ({ix.dir})")

    log_path = args.log or os.path.join(
        HERE, "logs", os.path.splitext(os.path.basename(args.output))[0] + ".jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    system = config.SYSTEM_B1 if args.mode == "rag" else config.LLM_ONLY_SYSTEM
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": git_commit(),
            "args": vars(args), "input_rows": len(df), "chat_model": config.CHAT_MODEL,
            "max_tokens": config.MAX_TOKENS, "temperature": args.temperature,
            "reasoning_effort": config.REASONING_EFFORT, "n": args.n,
            "system_prompt": system,
            "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest()}
    if retriever is not None:
        meta.update(query_embed_model=config.EMBED_QUERY_MODEL, top_k=args.k, query=args.query,
                    indexes={kb: ix.meta for kb, ix in retriever.indexes.items()})
    if args.split != "all":
        meta["split_sha256"] = hashlib.sha256(open(SPLIT_CSV, "rb").read()).hexdigest()
    with open(os.path.splitext(log_path)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    def complete(rec):
        return ("error" not in rec and rec.get("mode") == args.mode
                and rec.get("temperature") == args.temperature
                and rec.get("query", "full") == (args.query if args.mode == "rag" else "full")
                and (args.early_stop or len(rec.get("samples", [])) == args.n))

    done = {}
    if args.resume and os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # partially written last line
                if complete(rec):
                    done[rec["question_id"]] = rec
        print(f"Resuming: {len(done)} questions already done")
    lock = threading.Lock()
    ckpt = open(log_path, "a" if args.resume else "w", encoding="utf-8")

    def work(item):
        qid, question = item
        if qid in done:
            return done[qid]["letter"], done[qid]
        start = time.time()
        letter, record = answer_one(question, retriever, args)
        record = dict(question_id=qid, mode=args.mode,
                      kb=args.kb if args.mode == "rag" else None,
                      query=args.query if args.mode == "rag" else "full", model=config.CHAT_MODEL,
                      temperature=args.temperature, **record,
                      seconds=round(time.time() - start, 2))
        votes = "".join(s["letter"] or "-" for s in record["samples"])
        flag = " (fallback)" if record.get("fallback") else ""
        flag += " ERROR" if "error" in record else ""
        with lock:
            ckpt.write(json.dumps(record, ensure_ascii=False) + "\n")
            ckpt.flush()
            print(f"{qid}: ({letter}) [{votes}]{flag}", flush=True)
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
          f"unparsed samples {sum(r.get('parse_failures', 0) for r in recs)}; "
          f"max api_attempts {max((s['api_attempts'] for r in recs for s in r['samples']), default=0)}")
    if gold is not None:
        groups = [("all", list(range(len(recs))))]
        if cats is not None:
            groups += [(c, [i for i, x in enumerate(cats) if x == c]) for c in sorted(set(cats))]
        for name, idx in groups:
            acc = sum(recs[i]["correct"] for i in idx) / len(idx)
            print(f"  vote acc {name:12s}: {acc * 100:5.1f}%  ({len(idx)} q)")


if __name__ == "__main__":
    main()
