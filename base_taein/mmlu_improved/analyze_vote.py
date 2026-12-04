"""Summarize run_vote.py logs: per-sample accuracy, agreement, vote accuracy, and a
paired comparison of each vote with a baseline log (e.g. the original B0 run).

    python analyze_vote.py --split dev \
        --base B0=../../../RAG_yeeun/base_taein/openstax_BookRAG/logs/resp_mmlu_pro_full_llm.jsonl \
        T0=logs/b0_vote_t0_dev.jsonl T07=logs/b0_vote_t07_dev.jsonl T10=logs/b0_vote_t10_dev.jsonl

Gold answers and categories come from the input CSV and are used only here.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_b1"))
from compare import load_letters, paired  # noqa: E402  (mmlu_b1/compare.py)
from run_vote import SPLIT_CSV, vote      # noqa: E402

import json  # noqa: E402


def load_samples(path):
    """question_id -> list of sample letters (None = unparsed)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[str(rec["question_id"])] = [s["letter"] for s in rec["samples"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="NAME=run_vote log.jsonl")
    ap.add_argument("--input", default=os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--base", default=None, help="NAME=log.jsonl with a `letter` per question")
    args = ap.parse_args()

    gold = pd.read_csv(args.input, encoding="utf-8")
    gold["question_id"] = gold["question_id"].astype(str)
    if args.split != "all":
        split = pd.read_csv(SPLIT_CSV, dtype=str)
        keep = set(split.loc[split["split"] == args.split, "question_id"])
        gold = gold[gold["question_id"].isin(keep)].reset_index(drop=True)
    qids = gold["question_id"].tolist()
    ans = gold["answers"].astype(str).str.strip().str[1].tolist()   # "(X)" -> "X"
    cats = gold["category"].to_numpy()
    groups = [("all", np.ones(len(qids), dtype=bool))]
    groups += [(c, cats == c) for c in sorted(set(cats))]

    base = None
    if args.base:
        bname, bpath = args.base.split("=", 1)
        bl = load_letters(bpath)
        base = np.array([bl[q] == a for q, a in zip(qids, ans)])

    print(f"{len(qids)} questions ({args.split})")
    for spec in args.runs:
        name, path = spec.split("=", 1)
        samples = load_samples(path)
        missing = [q for q in qids if q not in samples]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} questions missing, e.g. {missing[:3]}")
        S = [samples[q] for q in qids]
        n = max(len(s) for s in S)
        per = np.array([[s[i] == a if i < len(s) else np.nan for i in range(n)]
                        for s, a in zip(S, ans)], dtype=float)
        voted = np.array([(vote(s) or "A") == a for s, a in zip(S, ans)])
        unanimous = np.array([len(set(s)) == 1 and s[0] is not None for s in S])
        distinct = np.array([len(set(x for x in s if x)) == len(s) for s in S])
        oracle = np.array([a in s for s, a in zip(S, ans)])
        unparsed = sum(x is None for s in S for x in s)
        print(f"\n== {name}  ({path})  samples/question {n}, unparsed samples {unparsed}")
        print(f"{'group':12s} {'n':>4s} {'1st':>6s} {'mean1':>6s} {'vote':>6s} {'oracle':>6s} "
              f"{'unanim':>6s} {'alldiff':>7s}"
              + (f"   vote vs {bname}: diff [95% CI] only_base/only_vote p" if base is not None else ""))
        for g, m in groups:
            line = (f"{g:12s} {m.sum():4d} {per[m, 0].mean() * 100:5.1f}% "
                    f"{np.nanmean(per[m]) * 100:5.1f}% {voted[m].mean() * 100:5.1f}% "
                    f"{oracle[m].mean() * 100:5.1f}% {unanimous[m].mean() * 100:5.1f}% "
                    f"{distinct[m].mean() * 100:6.1f}%")
            if base is not None:
                r = paired(base[m], voted[m])
                line += (f"   {r['diff'] * 100:+5.1f} [{r['ci'][0] * 100:+5.1f}, {r['ci'][1] * 100:+5.1f}]"
                         f" {r['only_a']:3d}/{r['only_b']:3d} p={r['p']:.3f}")
            print(line)
        if unanimous.any():
            print(f"  accuracy when unanimous {voted[unanimous].mean() * 100:.1f}% "
                  f"({unanimous.sum()} q), when split {voted[~unanimous].mean() * 100:.1f}% "
                  f"({(~unanimous).sum()} q)")


if __name__ == "__main__":
    main()
