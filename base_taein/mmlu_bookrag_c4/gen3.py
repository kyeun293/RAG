"""New reasoning samples for README 3.5 (T07, SHUF, BUDGET) and their combined salvage call.

    python gen3.py --variant SHUF --output logs/r3_SHUF_dev.jsonl            # 3 reasoning calls per question
    python gen3.py --variant SHUF --output logs/r3_SHUF_dev.jsonl --salvage  # 1 combined salvage call if any cut

Log lines follow ../mmlu_rag2/run_gen.py (question_id, valid_letters, samples with letter in the ORIGINAL
lettering, gold/category for evaluation only); SHUF samples also keep `perm` (shown letter -> original letter).
Salvage output: <log stem>.salvage_all.jsonl as ../mmlu_rag2/salvage.py --combined, read by compare_runs.py.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_rag2"))
from option_compare import split_options                # noqa: E402
from run_gen import SPLIT_CSV, chat, config, llm_messages, vote  # noqa: E402  (not modified)
from salvage import COMBINED_PROMPT                      # noqa: E402
from utils import extract_letter, option_letters         # noqa: E402

BUDGET_SENTENCE = ("Your reasoning has a hard length limit. Check each option at most once; if you are still "
                   "unsure, choose the most likely option instead of re-checking.")
# SHUF salvage "per": the call names, for each cut attempt, the option it supports in that attempt's own
# letters; the code maps them to the question's letters and votes (ties: first attempt).
PER_PROMPT = ("Your earlier reasoning attempts on this question were cut off before you gave an answer. Each "
              "attempt used its own option lettering, shown inside it:\n{attempts}\n\n"
              "For each attempt, choose the option its reasoning supports best, using that attempt's own letters. "
              "Reply with exactly these lines:\n{lines}")
VARIANTS = {"T07": dict(temperature=0.7), "SHUF": dict(temperature=1.0, shuffle=True),
            "BUDGET": dict(temperature=1.0, extra=BUDGET_SENTENCE)}


def shuffled(question, qid, i):
    """(prompt with options reordered, perm {shown letter: original letter}); sample 0 keeps the order."""
    stem, opts = split_options(question)
    orig = list(opts)
    order = orig[:]
    if i > 0:
        rng = random.Random(int(hashlib.sha256(f"{qid}#{i}".encode()).hexdigest(), 16))
        rng.shuffle(order)
    perm = {new: old for new, old in zip(orig, order)}
    return stem + "\n" + "\n".join(f"({new}) {opts[old]}" for new, old in perm.items()), perm


def messages_for(question, letters, extra):
    m = llm_messages(question, letters)
    if extra:
        m[0] = {"role": "system", "content": m[0]["content"] + "\n" + extra}
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--salvage", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--salvage-style", choices=["table", "list", "per"], default="table",
                    help="SHUF only: how a shuffled attempt's lettering is shown to the salvage call")
    ap.add_argument("--tag", default="", help="suffix of the salvage output name")
    args = ap.parse_args()
    v = VARIANTS[args.variant]
    df = pd.read_csv(os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"), dtype={"question_id": str})
    split = pd.read_csv(SPLIT_CSV, dtype=str)
    dev = set(split.loc[split["split"] == "dev", "question_id"])
    df = df[df["question_id"].isin(dev)].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    rows = {r.question_id: r for r in df.itertuples()}
    out_path = (os.path.splitext(args.output)[0] + ".salvage_all" + args.tag + ".jsonl") if args.salvage else args.output
    done = set()
    if os.path.exists(out_path):
        done = {r["question_id"] for r in map(json.loads, open(out_path, encoding="utf-8")) if "error" not in r}
    lock = threading.Lock()

    def gen(qid):
        row = rows[qid]
        question = str(row.prompts)
        letters = option_letters(question)
        rec = {"question_id": qid, "variant": args.variant, "model": config.CHAT_MODEL,
               "temperature": v["temperature"], "reasoning_effort": "low", "valid_letters": letters,
               "llm_calls": 0, "samples": []}
        try:
            for i in range(3):
                perm = None
                if v.get("shuffle"):
                    q_i, perm = shuffled(question, qid, i)
                    assert sorted(perm) == letters, (qid, sorted(perm), letters)
                else:
                    q_i = question
                rec["llm_calls"] += 1
                raw, reasoning, finish, usage, attempts = chat(messages_for(q_i, letters, v.get("extra")),
                                                               v["temperature"], "low")
                shown = extract_letter(raw, letters)
                s = {"raw": raw, "letter": perm[shown] if perm and shown else shown, "reasoning": reasoning,
                     "finish_reason": finish, "usage": usage, "api_attempts": attempts}
                if perm:
                    s["perm"], s["shown_letter"] = perm, shown
                rec["samples"].append(s)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["gold"], rec["category"] = str(row.answers).strip(), str(row.category)   # evaluation only
        return rec

    def salv(rec):
        qid, letters = rec["question_id"], rec["valid_letters"]
        cut = [j for j, s in enumerate(rec["samples"]) if s["finish_reason"] == "length"]
        parts = []
        for k, j in enumerate(cut, 1):
            s = rec["samples"][j]
            note = ""
            if s.get("perm") and any(a != b for a, b in s["perm"].items()):
                if args.salvage_style == "table":
                    note = ("(This attempt saw the options in a different order; its letters map to the question's "
                            "letters as " + ", ".join(f"its ({a}) = ({b})" for a, b in s["perm"].items()) + ".)\n")
                else:   # "list" / "per": the options exactly as this attempt saw them
                    opts = split_options(str(rows[qid].prompts))[1]
                    note = ("This attempt saw the options in this order (its letters refer to this list):\n"
                            + "\n".join(f"({a}) {opts[b]}" for a, b in s["perm"].items()) + "\n\n")
            parts.append(f"<attempt {k}>\n{note}{s['reasoning'] or ''}\n</attempt {k}>")
        m = messages_for(str(rows[qid].prompts), letters, v.get("extra"))
        per = args.salvage_style == "per" and v.get("shuffle")
        if per:
            tail = PER_PROMPT.format(attempts="\n".join(parts),
                                     lines="\n".join(f"Attempt {k}: (X)" for k in range(1, len(cut) + 1)))
        else:
            tail = COMBINED_PROMPT.format(attempts="\n".join(parts)) + (
                "\nGive X as the letter of the question above." if args.salvage_style == "list" and v.get("shuffle") else "")
        m[-1] = {"role": "user", "content": m[-1]["content"] + "\n\n" + tail}
        r = {"question_id": qid, "sample": cut}
        try:
            raw, _, finish, usage, attempts = chat(m, 1.0, "none")
            letter = extract_letter(raw, letters)
            if per:
                mapped = []
                for k, j in enumerate(cut, 1):
                    hit = re.search(rf"Attempt {k}\s*:\s*\(?([A-J])\)?", raw or "")
                    perm = rec["samples"][j].get("perm") or {c: c for c in letters}
                    mapped.append(perm.get(hit.group(1)) if hit else None)
                r["per_attempt"] = mapped
                letter = vote(mapped)
            r.update(raw=raw, letter=letter, finish_reason=finish, usage=usage, api_attempts=attempts)
        except Exception as exc:
            r["error"] = f"{type(exc).__name__}: {exc}"
        return r

    if args.salvage:
        recs = [json.loads(l) for l in open(args.output, encoding="utf-8")]
        recs = {r["question_id"]: r for r in recs if "error" not in r}
        assert len(recs) == len(rows), f"{len(rows) - len(recs)} questions lack reasoning samples"
        jobs = [r for q, r in recs.items() if q not in done and any(s["finish_reason"] == "length" for s in r["samples"])]
        fn = salv
    else:
        jobs = [q for q in rows if q not in done]
        fn = gen
    print(f"{len(jobs)} jobs ({len(done)} done)", flush=True)
    meta = {"variant": args.variant, "settings": v, "salvage": args.salvage, "model": config.CHAT_MODEL,
            "max_tokens": config.MAX_TOKENS, "system": messages_for("x", ["A"], v.get("extra"))[0]["content"]}
    with open(os.path.splitext(out_path)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    out = open(out_path, "a", encoding="utf-8")

    def work(job):
        r = fn(job)
        with lock:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{r['question_id']}: {[s.get('letter') for s in r.get('samples', [])] or r.get('letter')}"
                  + (f" ERROR {r['error']}" if "error" in r else ""), flush=True)
        return "error" not in r

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok = list(pool.map(work, jobs))
    out.close()
    print(f"done: {sum(ok)}/{len(jobs)} ok", flush=True)
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
