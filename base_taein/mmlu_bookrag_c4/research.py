"""Re-retrieval after the vote (README 3.2, "re-retrieval for the voted option"). No LLM call.

    python research.py --output logs/research_dev.jsonl

Candidates per question = letters chosen by finished samples, plus the letters named last in the final
1,500 characters of cut-off reasonings ("(X)" or "option X"), at most 3, most frequent first.
For each candidate, BookRAG-TW v2 retrieval (unchanged) with prompt = stem + candidate option + up to 600
characters of an attempt that argues for it (the finished response without its answer line, or the
reasoning tail) and the front v5 plan with queries emptied (concepts kept, as variant a).
Output in the format of option_retrieve.py ({question_id, hits: {letter: [chunks]}}) for verify.py --hits.
"""
import argparse
import json
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
import option_retrieve as orr              # noqa: E402  (installs the batched-embedding lookup)

MENTION = re.compile(r"\(([A-J])\)|\boption ([A-J])\b", re.I)
ANSWER_LINE = re.compile(r"\[ANSWER\].*", re.S)


def candidates(rec, letters):
    votes, support = Counter(), {}
    for s in rec["samples"]:
        if s["finish_reason"] != "length" and s["letter"]:
            votes[s["letter"]] += 2
            support.setdefault(s["letter"], ANSWER_LINE.sub("", s["raw"] or "").strip()[:600])
        elif s["finish_reason"] == "length":
            tail = (s["reasoning"] or "")[-1500:]
            found = [(a or b).upper() for a, b in MENTION.findall(tail)]
            found = [x for x in found if x in letters]
            if found:
                votes[found[-1]] += 1
                i = max(tail.rfind(f"({found[-1]})"), 0)
                support.setdefault(found[-1], tail[max(0, i - 300):i + 300])
    return [(c, support.get(c, "")) for c, _ in votes.most_common(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(os.path.dirname(HERE), "mmlu_rag2", "logs", "g_re-low_vote_t10_dev.jsonl"))
    ap.add_argument("--plans", default=os.path.join(HERE, "logs", "front_v5_run1_dev.jsonl"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.log, encoding="utf-8")]
    df = pd.read_csv(os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"),
                     usecols=["question_id", "prompts"], dtype={"question_id": str})
    prompts = dict(zip(df["question_id"], df["prompts"].astype(str)))
    plans = {r["question_id"]: r["plan"] for r in map(json.loads, open(args.plans, encoding="utf-8"))}
    done = set()
    if os.path.exists(args.output):
        done = {r["question_id"] for r in map(json.loads, open(args.output, encoding="utf-8")) if "error" not in r}
    retriever = orr.BookRetriever(["textbooks", "wiki"])
    model = orr.cfg.b1.EMBED_QUERY_MODEL
    out, wlock = open(args.output, "a", encoding="utf-8"), threading.Lock()

    def work(rec):
        q = rec["question_id"]
        row = {"question_id": q}
        try:
            stem, opts = orr.split_options(prompts[q])
            plan = plans[q]
            sub = {"domain": plan.get("domain"), "concepts": plan.get("concepts", []), "queries": []}
            jobs = {c: f"{stem}\n({c}) {opts.get(c, '')}\n{why}".strip() for c, why in candidates(rec, list(opts))}
            texts = sorted(set(jobs.values()) | ({", ".join(sub["concepts"])} if sub["concepts"] else set()))
            if jobs:
                for t, v in zip(texts, orr._real_embed(texts, model)):
                    with orr._lock:
                        orr._cache[(model, t)] = v
            row["hits"] = {c: retriever.retrieve(p, sub)[0] for c, p in jobs.items()}
            row["candidates"] = list(jobs)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        with wlock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{q}: {row.get('candidates')}{' ERROR ' + row['error'] if 'error' in row else ''}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, [r for r in recs if r["question_id"] not in done]))
    out.close()
    ok = {r["question_id"] for r in map(json.loads, open(args.output, encoding="utf-8")) if "error" not in r}
    print(f"done: {len(ok)}/{len(recs)}", flush=True)
    sys.exit(0 if len(ok) == len(recs) else 1)


if __name__ == "__main__":
    main()
