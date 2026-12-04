"""Offline mixing of no-context (B0) and context (B1) samples into one N-call vote.

    python mix_vote.py --split dev --llm logs/b0_vote_t0_dev.jsonl --rag logs/b1tw_vote_t0_dev.jsonl \
        --base B0=../../../RAG_yeeun/base_taein/openstax_BookRAG/logs/resp_mmlu_pro_full_llm.jsonl

For each split (j no-context + N-j context samples), the first j samples of the llm log
and the first N-j samples of the rag log vote together, so no new LLM call is made and
every mix uses at most N calls. Ties (all different) go to the first sample in the
order given by --first (rag or llm). Gold answers are used only for scoring.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_b1"))
from compare import load_letters, paired  # noqa: E402  (mmlu_b1/compare.py)
from run_vote import DEFAULT_LETTER, SPLIT_CSV, vote  # noqa: E402


def load_samples(path):
    with open(path, encoding="utf-8") as f:
        return {str(r["question_id"]): [s["letter"] for s in r["samples"]]
                for r in map(json.loads, filter(str.strip, f))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="run_vote.py log, --mode llm")
    ap.add_argument("--rag", required=True, help="run_vote.py log, --mode rag")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--first", choices=["rag", "llm"], default="rag", help="tie-break order")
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
    qids, cats = gold["question_id"].tolist(), gold["category"].to_numpy()
    ans = gold["answers"].astype(str).str.strip().str[1].tolist()
    L, R = load_samples(args.llm), load_samples(args.rag)
    for q in qids:
        assert len(L[q]) >= args.n and len(R[q]) >= args.n, f"{q}: fewer than {args.n} samples"

    base = None
    if args.base:
        bname, bpath = args.base.split("=", 1)
        bl = load_letters(bpath)
        base = np.array([bl[q] == a for q, a in zip(qids, ans)])

    print(f"{len(qids)} questions ({args.split}); llm={args.llm}; rag={args.rag}; ties -> {args.first} first")
    names = sorted(set(cats))
    print(f"{'no-ctx+ctx':10s} {'all':>6s} " + " ".join(f"{c[:6]:>6s}" for c in names)
          + (f"   all vs {bname}: diff [95% CI] p" if base is not None else ""))
    for j in range(args.n + 1):
        votes = []
        for q in qids:
            lo, ra = L[q][:j], R[q][:args.n - j]
            votes.append(vote(ra + lo if args.first == "rag" else lo + ra) or DEFAULT_LETTER)
        ok = np.array([v == a for v, a in zip(votes, ans)])
        line = f"{j} + {args.n - j}      {ok.mean() * 100:5.1f}% " + " ".join(
            f"{ok[cats == c].mean() * 100:5.1f}%" for c in names)
        if base is not None:
            r = paired(base, ok)
            line += (f"   {r['diff'] * 100:+5.1f} [{r['ci'][0] * 100:+5.1f}, {r['ci'][1] * 100:+5.1f}]"
                     f" p={r['p']:.3f}")
        print(line)


if __name__ == "__main__":
    main()
