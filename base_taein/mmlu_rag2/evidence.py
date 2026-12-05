"""D1 diagnostic (analysis only, uses the gold answer): do retrieved passages contain evidence?

Usage (from base_taein/mmlu_rag2/):
    python evidence.py --hits-from ../mmlu_improved/logs/b1tw_vote_t10_dev.jsonl --output logs/d1_b1tw_dev150.jsonl

Sample: 30 dev questions per field (150), fixed seed. For each question, one solar-mini4 call
(reasoning none, T=0) sees the question, the gold answer and the passages, and labels each
passage 2 (decisive: states what makes the gold option correct or rules out its main
competitors), 1 (on topic, not decisive), 0 (irrelevant). This is not part of the QA system:
it uses the gold answer and only measures how much retrieval could help.
Retrieval variants are compared by the share of questions with at least one label 2.
--qids FILE replaces the 150-question sample (e.g. the questions whose reasonings were all cut off);
--blind: the judge does NOT see the gold answer (BLIND_SYSTEM). This is the evidence filter a
system could run (one LLM call per question); its labels are not used with the gold answer.
--wrong-log LOG also reports the rate on questions that G (that log + combined salvage) got wrong.
"""
import argparse
import json
import os
import random
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from run_gen import chat, config

SEED = 20261205
PER_FIELD = 30
JUDGE_SYSTEM = """You audit retrieved passages for a multiple-choice exam question. You are given the question, its correct answer, and numbered passages.
For each passage give one label:
2 = the passage states information that by itself establishes why the correct option is right, or decisively rules out the main competing options;
1 = the passage is on the same topic but would not decide the answer;
0 = irrelevant.
Reply with one short sentence per passage, then a final line exactly like: LABELS: [x, x, x, x, x]"""


BLIND_SYSTEM = """You check retrieved passages for a multiple-choice exam question. You are given the question and numbered passages, but not the answer.
For each passage give one label:
2 = the passage states a specific fact, definition, rule or figure that would let an expert decide between the options (it points to one option or rules out the main competitors);
1 = the passage is on the same topic but would not decide between the options;
0 = irrelevant.
Do not answer the question. Reply with one short sentence per passage, then a final line exactly like: LABELS: [x, x, x, x, x]"""


def sample_ids(df):
    split = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "mmlu_improved", "splits", "split.csv"), dtype=str)
    dev = df[df["question_id"].isin(set(split.loc[split["split"] == "dev", "question_id"]))]
    rng = random.Random(SEED)
    ids = []
    for cat in sorted(dev["category"].unique()):
        pool = sorted(dev.loc[dev["category"] == cat, "question_id"])
        ids += rng.sample(pool, PER_FIELD)
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hits-from", required=True, help="log whose records have 'retrieved'")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--qids", default=None)
    parser.add_argument("--wrong-log", default=None)
    parser.add_argument("--blind", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"), dtype={"question_id": str})
    ids = open(args.qids).read().split() if args.qids else sample_ids(df)
    row = df.set_index("question_id")
    hits = {}
    for line in open(args.hits_from, encoding="utf-8"):
        r = json.loads(line)
        if r["question_id"] in ids:
            hits[r["question_id"]] = r["retrieved"]
    assert len(hits) == len(ids), "hits log lacks sampled questions"

    lock = threading.Lock()
    out = open(args.output, "w", encoding="utf-8")

    def work(qid):
        passages = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits[qid], 1))
        user = (f"Question:\n{row.at[qid, 'prompts']}\n\n" +
                ("" if args.blind else f"Correct answer: {row.at[qid, 'answers']}\n\n") + f"Passages:\n{passages}")
        rec = {"question_id": qid, "category": row.at[qid, "category"], "n_passages": len(hits[qid]),
               "kbs": [h["kb"] for h in hits[qid]]}
        try:
            raw, *_ = chat([{"role": "system", "content": BLIND_SYSTEM if args.blind else JUDGE_SYSTEM}, {"role": "user", "content": user}], 0.0, "none")
            m = re.search(r"LABELS:\s*\[([0-9,\s]+)\]", raw)
            labels = [int(x) for x in m.group(1).replace(" ", "").split(",") if x] if m else None
            if labels is not None and len(labels) != len(hits[qid]):
                labels = None
            rec.update(raw=raw, labels=labels)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        recs = list(pool.map(work, ids))
    out.close()

    ok = [r for r in recs if r.get("labels")]
    print(f"{len(ok)}/{len(recs)} labeled (errors {sum('error' in r for r in recs)})")
    by = defaultdict(list)
    for r in ok:
        by[r["category"]].append(r)
        by["all"].append(r)
    for cat in ["all"] + sorted(k for k in by if k != "all"):
        rs = by[cat]
        dec = sum(2 in r["labels"] for r in rs)
        top = sum(max(r["labels"]) >= 1 for r in rs)
        print(f"  {cat:11s} n={len(rs):3d}  any decisive {100 * dec / len(rs):5.1f}%  any on-topic {100 * top / len(rs):5.1f}%")
    if args.wrong_log:
        import analyze as A
        from option_compare import base_votes
        g = A.load(args.wrong_log)
        comb = {r["question_id"]: r["letter"] for r in map(json.loads, open(
            os.path.splitext(args.wrong_log)[0] + ".salvage_all.jsonl", encoding="utf-8"))}
        wrong = [r for r in ok if f"({A.vote(base_votes(g[r['question_id']], comb)) or 'A'})" != g[r["question_id"]]["gold"]]
        print(f"  G wrong     n={len(wrong):3d}  any decisive {100 * sum(2 in r['labels'] for r in wrong) / max(1, len(wrong)):5.1f}%")
    kb2 = Counter(kb for r in ok for kb, lab in zip(r["kbs"], r["labels"]) if lab == 2)
    print(f"  decisive passages by KB: {dict(kb2)}")


if __name__ == "__main__":
    main()
