"""Offline check for KB pruning: do the questions that retrieval hurts share documents? (no API call)

Usage (from base_taein/mmlu_rag2/):
    python doc_harm.py

Uses the attempt-1 dev logs (B0 vote vs B1-TW vote, T = 0 / 0.7 / 1.0, same B1-TW top-5 retrieval).
Per question and T: harm = B0 right and B1-TW wrong, help = the reverse. A document's net harm is
(harm − help) summed over the 3 T pairs and over the dev questions whose top-5 contains it.
Also: how many test-question wiki passages (B1-TW, 1,977-question run; retrieval only, no answers)
come from documents seen in dev retrieval, and how many dev passages look like reference lists / tables.
"""
import json
import os
import re
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
IMP = os.path.join(BASE, "mmlu_improved", "logs")
T_PAIRS = [("b0_vote_t0_dev", "b1tw_vote_t0_dev"), ("b0_vote_t07_dev", "b1tw_vote_t07_dev"),
           ("b0_vote_t10_dev", "b1tw_vote_t10_dev")]


def load(name):
    with open(os.path.join(IMP, name + ".jsonl"), encoding="utf-8") as f:
        return {r["question_id"]: r for r in map(json.loads, f)}


def main():
    titles = {}
    for line in open(os.path.join(BASE, "mmlu_b1", "index", "textbooks", "docs.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        titles[d["doc_id"]] = d.get("title", "")
    net, app = Counter(), Counter()
    first = None
    for b0n, rgn in T_PAIRS:
        b0, rg = load(b0n), load(rgn)
        first = first or rg
        out = Counter()
        for q, r in rg.items():
            o = 1 if b0[q]["correct"] and not r["correct"] else -1 if r["correct"] and not b0[q]["correct"] else 0
            out[o] += 1
            for d in {h["doc_id"] for h in r["retrieved"]}:
                net[d] += o
        print(f"{rgn}: harm {out[1]}, help {out[-1]}, same {out[0]}")
    for r in load(T_PAIRS[-1][1]).values():   # appearances counted once per question (T=1.0 retrieval)
        for d in {h["doc_id"] for h in r["retrieved"]}:
            app[d] += 1
    print(f"distinct documents in dev top-5: {len(app)}; by number of questions: "
          f"{dict(sorted(Counter(min(v, 5) for v in app.values()).items()))} (5 = 5+)")
    for kb, is_wiki in [("wiki", True), ("textbooks", False)]:
        ds = [d for d in app if d.startswith("wiki:") == is_wiki]
        a, n = sum(app[d] for d in ds), sum(net[d] for d in ds)
        print(f"{kb}: documents {len(ds)}, appearances {a}, net harm {n:+d}, per appearance {n / a:.3f}")
    print("top net-harm documents (net, questions, id, title):")
    for d, v in net.most_common(10):
        print(f"  {v:+d}  {app[d]:3d}  {d}  {titles.get(d, '')}")

    split = pd.read_csv(os.path.join(BASE, "mmlu_improved", "splits", "split.csv"), dtype=str)
    split = dict(zip(split["question_id"], split["split"]))
    seen = set(app)
    hit = tot = 0
    for line in open(os.path.join(BASE, "mmlu_b1", "logs", "b1_tw.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if split.get(r.get("question_id")) == "test" and "retrieved" in r:
            ws = [h["doc_id"] for h in r["retrieved"] if h["doc_id"].startswith("wiki:")]
            tot += len(ws)
            hit += sum(d in seen for d in ws)
    print(f"test wiki passages from documents seen in dev top-5: {hit}/{tot} ({100 * hit / tot:.1f}%)")

    pat = re.compile(r"\b(ISBN|References|Bibliography|Retrieved|doi:|pp\.|Index)\b")
    junk = Counter()
    n = 0
    for r in first.values():
        for h in r["retrieved"]:
            n += 1
            t = h["text"]
            if pat.search(t) or sum(c.isdigit() for c in t) / max(len(t), 1) > 0.15:
                junk[h["kb"]] += 1
    print(f"reference-list / number-table-like dev passages (heuristic): {sum(junk.values())}/{n} {dict(junk)}")


if __name__ == "__main__":
    main()
