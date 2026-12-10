"""4th agent call: verifier / re-answer after the 3-sample vote (README section 3.2).

    python verify.py --log ../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl --hits logs/optret_a_dev.jsonl \
        --prompt p1 --output logs/ver_p1_ev_dev.jsonl

One LLM call per question (all questions of --log; which questions would make the call in the final system
is decided offline by verify_report.py). The call sees the B0 prompt, the per-option passages (--hits,
top --k per option; a passage retrieved for several options is shown once with those letters; --hits none
= no passages) and the 3 earlier attempts: the final response of finished samples, the reasoning of cut-off
samples. Output line: {question_id, majority, raw, letter, finish_reason, usage, api_attempts, n_passages}.
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_rag2"))
from run_gen import chat, config, llm_messages, vote  # noqa: E402  (not modified)
from utils import extract_letter                      # noqa: E402

PASSAGE_SENTENCE = ("Passages retrieved for the options are given; they may be incomplete or only partly "
                    "relevant. Use them when they apply, otherwise rely on your own expert knowledge.")

PROMPTS = {
    # p1: per-option check against the passages, re-answer only on a clear mismatch.
    "p1": ("Earlier attempts at this question:\n{attempts}\n\nMajority answer so far: {majority}\n\n"
           "Verify it. For each option, write one short line saying whether {source} support or contradict it. "
           "If {source} contradict the majority answer or clearly support a different option, answer again; "
           "otherwise keep the majority answer. Finish with exactly one final line: [ANSWER]: (X)"),
    # p2: neutral re-answer; the attempts are only input, not a default.
    "p2": ("Earlier attempts at this question (they may be wrong; a cut-off attempt has no answer):\n{attempts}\n\n"
           "Majority answer so far: {majority}\n\n"
           "For each option, state in a few words whether {source} support it, contradict it, or say nothing about it. "
           "Then choose the option that best fits {source} and expert knowledge, even if it differs from the "
           "earlier attempts. Finish with exactly one final line: [ANSWER]: (X)"),
}
SOURCE = {True: "the passages", False: "your knowledge"}


def attempts_text(rec):
    parts = []
    for n, s in enumerate(rec["samples"], 1):
        if s["finish_reason"] == "length":
            parts.append(f"<attempt {n}>\nCut off before answering. Its reasoning:\n{s['reasoning'] or ''}\n</attempt {n}>")
        else:
            parts.append(f"<attempt {n}>\n{s['raw']}\n</attempt {n}>")
    return "\n".join(parts)


def finished_letters(rec):
    return [s["letter"] for s in rec["samples"] if s["finish_reason"] != "length"]


def passages_block(hits, k):
    seen = {}
    for c, hs in hits.items():
        for h in hs[:k]:
            key = (h["kb"], h["chunk_id"])
            seen.setdefault(key, {"text": h["text"], "for": []})["for"].append(c)
    lines = [f"[P{n}] (retrieved for {', '.join(f'({c})' for c in p['for'])})\n{p['text']}"
             for n, p in enumerate(seen.values(), 1)]
    return "Passages:\n" + "\n\n".join(lines), len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--hits", required=True, help="option_retrieve.py log, or 'none'")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), required=True)
    ap.add_argument("--effort", default="none")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"),
                     usecols=["question_id", "prompts"], dtype={"question_id": str})
    prompts = dict(zip(df["question_id"], df["prompts"].astype(str)))
    recs = [json.loads(l) for l in open(args.log, encoding="utf-8")][:args.limit]
    use_ev = args.hits != "none"
    hits = {}
    if use_ev:
        hits = {r["question_id"]: r["hits"] for r in map(json.loads, open(args.hits, encoding="utf-8"))
                if "error" not in r}
        assert all(r["question_id"] in hits for r in recs), "--hits lacks questions"
    done = set()
    if os.path.exists(args.output):
        done = {r["question_id"] for r in map(json.loads, open(args.output, encoding="utf-8")) if "error" not in r}
    todo = [r for r in recs if r["question_id"] not in done]
    print(f"{len(todo)} questions to verify ({len(done)} done)", flush=True)
    meta = {"args": vars(args), "prompt": PROMPTS[args.prompt], "passage_sentence": PASSAGE_SENTENCE if use_ev else None,
            "model": config.CHAT_MODEL, "max_tokens": config.MAX_TOKENS}
    with open(os.path.splitext(args.output)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    lock = threading.Lock()
    out = open(args.output, "a", encoding="utf-8")

    def work(rec):
        q, letters = rec["question_id"], rec["valid_letters"]
        majority = vote(finished_letters(rec))
        messages = llm_messages(prompts[q], letters)
        row = {"question_id": q, "majority": majority}
        if use_ev:
            block, row["n_passages"] = passages_block(hits[q], args.k)
            messages[0] = {"role": "system", "content": messages[0]["content"] + "\n" + PASSAGE_SENTENCE}
            messages[1] = {"role": "user", "content": block + "\n\n" + messages[1]["content"]}
        maj = f"({majority})" if majority else "none (every attempt was cut off)"
        extra = PROMPTS[args.prompt].format(attempts=attempts_text(rec), majority=maj, source=SOURCE[use_ev])
        messages[1] = {"role": "user", "content": messages[1]["content"] + "\n\n" + extra}
        try:
            raw, _, finish, usage, attempts = chat(messages, args.temperature, args.effort)
            row.update(raw=raw, letter=extract_letter(raw, letters) if finish != "length" else None,
                       finish_reason=finish, usage=usage, api_attempts=attempts)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{q}: maj {majority} -> {row.get('letter')}{' ERROR ' + row['error'] if 'error' in row else ''}",
                  flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))
    out.close()
    rows = [json.loads(l) for l in open(args.output, encoding="utf-8")]
    ok = {r["question_id"] for r in rows if "error" not in r}
    print(f"done: {len(ok)}/{len(recs)} without error", flush=True)
    sys.exit(0 if all(r["question_id"] in ok for r in recs) else 1)


if __name__ == "__main__":
    main()
