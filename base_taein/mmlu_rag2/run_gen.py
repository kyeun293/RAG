"""B0 / B1 majority vote with a chosen reasoning_effort.

Usage (from base_taein/mmlu_rag2/):
    python run_gen.py --split dev --n 3 --temperature 1.0 --reasoning-effort high \
        --output results/g_re-high_vote_t10_dev.csv

Prompt is the B0 prompt (yeeun LLM_ONLY_SYSTEM, user "Question:\\n{prompt}\\n\\nValid options: ...")
via mmlu_improved/run_vote.llm_messages, so the only change from the dev B0 vote
(mmlu_improved results/b0_vote_t10_dev.csv) is reasoning_effort. Every call uses
solar-mini4, max_tokens 4096 (reasoning tokens included) and --temperature.
Vote, tie rule, fallback and early stop are those of run_vote.py.

The log (logs/<output name>.jsonl) keeps every sample with its reasoning text,
finish_reason and token usage, so truncation at 4096 can be counted.

--hits-from LOG: B1 mode. The top-k passages of each question are read from an earlier
B1 run log (mmlu_improved logs/b1tw_vote_t10_dev.jsonl: textbooks + wiki, top 5, whole
prompt as query), so the context is identical to that run; messages are mmlu_b1
build_messages (SYSTEM_B1 + "Context: [1] ...").
--short appends SHORT_SENTENCE to the system prompt. --qids FILE keeps only those ids.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_improved"))

import run_vote                                  # noqa: E402  (imports mmlu_b1 config)
from run_vote import MAX_LLM_CALLS, SPLIT_CSV, decided, llm_messages, vote  # noqa: E402
from run import build_messages, git_commit       # noqa: E402  (mmlu_b1/run.py)
from utils import DEFAULT_LETTER, extract_letter, format_response, option_letters  # noqa: E402

config = run_vote.config
EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
SHORT_SENTENCE = ("Keep your reasoning brief: decide efficiently and do not re-examine "
                  "options you have already ruled out.")


def make_messages(question, letters, hits, short):
    messages = build_messages(question, letters, hits) if hits is not None else llm_messages(question, letters)
    if short:
        messages[0] = {"role": "system", "content": messages[0]["content"] + "\n" + SHORT_SENTENCE}
    return messages


def chat(messages, temperature, effort, max_attempts=6):
    """One LLM invocation (retried on rate-limit / connection / 5xx errors).
    Returns (content, reasoning, finish_reason, usage, attempts)."""
    assert config.MAX_TOKENS <= 4096
    for attempt in range(max_attempts):
        try:
            r = config.base_llm.get_client().chat.completions.create(
                model=config.CHAT_MODEL, messages=messages, temperature=temperature,
                max_tokens=config.MAX_TOKENS, reasoning_effort=effort)
            m = r.choices[0].message
            reasoning = getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning")
            u = r.usage
            usage = {"prompt": u.prompt_tokens, "completion": u.completion_tokens,
                     "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", None)} if u else None
            return m.content or "", reasoning, r.choices[0].finish_reason, usage, attempt + 1
        except run_vote._RETRY:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)


def answer_one(question, args, hits=None):
    letters = option_letters(question)
    record = {"valid_letters": letters, "llm_calls": 0, "samples": []}
    if hits is not None:
        record["retrieved"] = hits
    try:
        messages = make_messages(question, letters, hits, args.short)
        for _ in range(args.n):
            if args.early_stop and decided([s["letter"] for s in record["samples"]], args.n):
                break
            assert record["llm_calls"] < MAX_LLM_CALLS
            record["llm_calls"] += 1
            raw, reasoning, finish, usage, attempts = chat(messages, args.temperature, args.reasoning_effort)
            record["samples"].append({"raw": raw, "letter": extract_letter(raw, letters),
                                      "reasoning": reasoning, "finish_reason": finish,
                                      "usage": usage, "api_attempts": attempts})
    except Exception as exc:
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
    parser.add_argument("--input", default=os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"))
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, required=True)
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--hits-from", default=None, help="B1 mode: reuse retrieved passages from this log")
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--qids", default=None, help="file with one question_id per line")
    parser.add_argument("--log-dir", default=os.path.join(HERE, "logs"), help="where the jsonl log goes")
    args = parser.parse_args()
    assert 1 <= args.n <= MAX_LLM_CALLS

    df = pd.read_csv(args.input, encoding="utf-8")
    df["question_id"] = df["question_id"].astype(str)
    if args.split != "all":
        split = pd.read_csv(SPLIT_CSV, dtype=str)
        keep = set(split.loc[split["split"] == args.split, "question_id"])
        df = df[df["question_id"].isin(keep)].reset_index(drop=True)
        assert len(df) == len(keep), "split ids missing from input"
    if args.qids:
        keep = set(open(args.qids).read().split())
        df = df[df["question_id"].isin(keep)].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    ids = df["question_id"].tolist()
    hits = None
    if args.hits_from:
        hits = {}
        with open(args.hits_from, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                hits[r["question_id"]] = [{k: h[k] for k in ("kb", "chunk_id", "doc_id", "char_start", "score", "text")}
                                          for h in r["retrieved"]]
        assert all(q in hits for q in ids), "--hits-from log lacks some questions"

    log_path = os.path.join(args.log_dir, os.path.splitext(os.path.basename(args.output))[0] + ".jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    system = (config.SYSTEM_B1 if hits is not None else config.LLM_ONLY_SYSTEM) + \
        ("\n" + SHORT_SENTENCE if args.short else "")
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": git_commit(),
            "args": vars(args), "input_rows": len(df), "chat_model": config.CHAT_MODEL,
            "max_tokens": config.MAX_TOKENS, "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort, "n": args.n, "system_prompt": system,
            "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest()}
    if args.split != "all":
        meta["split_sha256"] = hashlib.sha256(open(SPLIT_CSV, "rb").read()).hexdigest()
    with open(os.path.splitext(log_path)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    def complete(rec):
        return ("error" not in rec and rec.get("temperature") == args.temperature
                and rec.get("reasoning_effort") == args.reasoning_effort
                and rec.get("mode") == ("rag" if hits is not None else "llm") and rec.get("short") == args.short
                and (args.early_stop or len(rec.get("samples", [])) == args.n))

    done = {}
    if args.resume and os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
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
        letter, record = answer_one(question, args, hits[qid] if hits is not None else None)
        record = dict(question_id=qid, mode="rag" if hits is not None else "llm", model=config.CHAT_MODEL,
                      temperature=args.temperature, reasoning_effort=args.reasoning_effort, short=args.short,
                      **record, seconds=round(time.time() - start, 2))
        votes = "".join(s["letter"] or "-" for s in record["samples"])
        cut = sum(s["finish_reason"] == "length" for s in record["samples"])
        flag = (" (fallback)" if record.get("fallback") else "") + (f" CUT{cut}" if cut else "")
        flag += " ERROR" if "error" in record else ""
        with lock:
            ckpt.write(json.dumps(record, ensure_ascii=False) + "\n")
            ckpt.flush()
            print(f"{qid}: ({letter}) [{votes}] {record['seconds']}s{flag}", flush=True)
        return letter, record

    items = list(zip(ids, df["prompts"].astype(str)))
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(work, items))
    ckpt.close()

    gold = df["answers"].astype(str).str.strip().tolist() if "answers" in df.columns else None
    cats = df["category"].astype(str).tolist() if "category" in df.columns else None
    responses = []
    with open(log_path, "w", encoding="utf-8") as log:
        for i, (letter, record) in enumerate(results):
            if gold is not None:                         # evaluation only, after answering
                record["gold"] = gold[i]
                record["correct"] = f"({letter})" == gold[i]
            if cats is not None:
                record["category"] = cats[i]
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            responses.append(format_response(letter))

    assert len(responses) == len(df)
    pd.DataFrame({"question_id": ids, "responses": responses}).to_csv(
        args.output, index=False, encoding="utf-8")
    print(f"Saved {len(responses)} responses to {args.output}; log: {log_path}")

    recs = [r for _, r in results]
    samples = [s for r in recs for s in r["samples"]]
    calls = [r.get("llm_calls", 0) for r in recs]
    comp = sorted(s["usage"]["completion"] for s in samples if s.get("usage"))
    print(f"  LLM calls/question: max {max(calls)}, mean {sum(calls) / len(calls):.2f}; "
          f"fallbacks {sum(r.get('fallback', False) for r in recs)}; "
          f"errors {sum('error' in r for r in recs)}; "
          f"unparsed samples {sum(r.get('parse_failures', 0) for r in recs)}; "
          f"truncated (finish=length) {sum(s['finish_reason'] == 'length' for s in samples)}/{len(samples)}")
    if comp:
        print(f"  completion tokens: median {comp[len(comp) // 2]}, p95 {comp[int(len(comp) * .95)]}, max {comp[-1]}")
    if gold is not None:
        groups = [("all", list(range(len(recs))))]
        if cats is not None:
            groups += [(c, [i for i, x in enumerate(cats) if x == c]) for c in sorted(set(cats))]
        for name, idx in groups:
            acc = sum(recs[i]["correct"] for i in idx) / len(idx)
            print(f"  vote acc {name:12s}: {acc * 100:5.1f}%  ({len(idx)} q)")


if __name__ == "__main__":
    main()
