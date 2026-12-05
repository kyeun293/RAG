"""Offline: dev accuracy and D1 evidence rate by MMLU-Pro source subject (`src`). No API call.

Usage (from base_taein/mmlu_rag2/):
    python src_breakdown.py

results/mmlu_pro_src.csv maps our 1,977 question_ids to the `src` field of the public MMLU-Pro test
set (TIGER-Lab/MMLU-Pro, data/test-00000-of-00001.parquet, joined on question_id = "mmlupro-<id>";
all 1,977 match and every category agrees). Analysis only: `src` is never used for retrieval or answering.
G = reasoning low + combined salvage, first run, "all-one" rule of analyze.py (74.6%).
"""
import json
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import load, vote  # noqa: E402

IMP = os.path.join(os.path.dirname(HERE), "mmlu_improved", "logs")


def main():
    src = dict(pd.read_csv(os.path.join(HERE, "results", "mmlu_pro_src.csv")).values)
    print("1,977 questions by category / src:")
    allq = pd.DataFrame({"src": pd.Series(src)})
    allq["cat"] = allq.src.str.split("-").str[-1]
    print(allq.src.value_counts().sort_index().to_string(), "\n")

    b0 = load(os.path.join(IMP, "b0_vote_t10_dev.jsonl"))
    b1 = load(os.path.join(IMP, "b1tw_vote_t10_dev.jsonl"))
    g = load(os.path.join(HERE, "logs", "g_re-low_vote_t10_dev.jsonl"))
    comb = {r["question_id"]: r["letter"]
            for r in map(json.loads, open(os.path.join(HERE, "logs", "g_re-low_vote_t10_dev.salvage_all.jsonl"),
                                          encoding="utf-8")) if "error" not in r}

    def g_letters(r):
        keep = [s["letter"] for s in r["samples"] if s["finish_reason"] != "length"]
        if len(keep) < len(r["samples"]) and r["question_id"] in comb:
            keep.append(comb[r["question_id"]])
        return keep

    dec = {}
    for path in glob.glob(os.path.join(HERE, "logs", "d1_hyde_k20_cut3_r*.jsonl")):
        for r in map(json.loads, open(path, encoding="utf-8")):
            if "labels" in r:
                dec[r["question_id"]] = dec.get(r["question_id"], False) or 2 in r["labels"]

    rows = [dict(src=src[q], B0=b0[q]["correct"], B1TW=b1[q]["correct"],
                 G=f"({vote(g_letters(r)) or 'A'})" == r["gold"],
                 cut3=all(s["finish_reason"] == "length" for s in r["samples"]),
                 dec=dec.get(q)) for q, r in g.items()]
    d = pd.DataFrame(rows)
    print(f"dev {len(d)}: B0 vote {100 * d.B0.mean():.1f}%, B1-TW vote {100 * d.B1TW.mean():.1f}%, G {100 * d.G.mean():.1f}%")
    t = d.groupby("src").agg(n=("G", "size"), B0=("B0", "mean"), B1TW=("B1TW", "mean"), G=("G", "mean"),
                             G_wrong=("G", lambda x: int((~x).sum())), cut3=("cut3", "mean"),
                             n_cut3=("cut3", "sum"), d1_hyde20=("dec", lambda x: x.dropna().astype(float).mean()))
    for c in ("B0", "B1TW", "G", "cut3", "d1_hyde20"):
        t[c] = (100 * t[c]).round(0)
    print(t.sort_values("G_wrong", ascending=False).to_string())


if __name__ == "__main__":
    main()
