"""Offline uncertainty gate: add context samples only when the no-context samples disagree.

    python uncertain_vote.py --split dev --llm logs/b0_vote_t10_dev.jsonl --rag logs/b1tw_vote_t10_dev.jsonl

Each policy starts with the first few llm-log (B0 prompt) samples. If they agree, that
letter is the answer; otherwise rag-log (context) samples are added and voted on.
Every policy stays within 5 LLM calls per question; no new call is made. Gold answers
are used only for scoring.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_b1"))
from compare import paired  # noqa: E402  (mmlu_b1/compare.py)
from run_vote import DEFAULT_LETTER, SPLIT_CSV, vote  # noqa: E402


def load_samples(path):
    with open(path, encoding="utf-8") as f:
        return {str(r["question_id"]): [s["letter"] for s in r["samples"]]
                for r in map(json.loads, filter(str.strip, f))}


def agree(xs):
    return xs[0] is not None and len(set(xs)) == 1


# name -> f(llm samples, rag samples) = (letter, llm calls, context used)
POLICIES = {
    "B0 vote (3, early stop)":
        lambda l, r: (vote(l), 2 if agree(l[:2]) else 3, False),
    "B0 2 agree -> done; else vote(B0 2 + RAG 3)":
        lambda l, r: (l[0], 2, False) if agree(l[:2]) else (vote(l[:2] + r[:3]), 5, True),
    "B0 2 agree -> done; else vote(RAG 3)":
        lambda l, r: (l[0], 2, False) if agree(l[:2]) else (vote(r[:3]), 5, True),
    "B0 2 agree -> done; else vote(B0 2 + RAG 1)":
        lambda l, r: (l[0], 2, False) if agree(l[:2]) else (vote(l[:2] + r[:1]), 3, True),
    "B0 3 agree -> done; else vote(B0 3 + RAG 2)":
        lambda l, r: (l[0], 3, False) if agree(l[:3]) else (vote(l[:3] + r[:2]), 5, True),
    "B0 3 agree -> done; else vote(RAG 2 + B0 3)":
        lambda l, r: (l[0], 3, False) if agree(l[:3]) else (vote(r[:2] + l[:3]), 5, True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="run_vote.py log, --mode llm, 3 samples")
    ap.add_argument("--rag", required=True, help="run_vote.py log, --mode rag, 3 samples")
    ap.add_argument("--input", default=os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    args = ap.parse_args()

    gold = pd.read_csv(args.input, encoding="utf-8")
    gold["question_id"] = gold["question_id"].astype(str)
    if args.split != "all":
        split = pd.read_csv(SPLIT_CSV, dtype=str)
        keep = set(split.loc[split["split"] == args.split, "question_id"])
        gold = gold[gold["question_id"].isin(keep)].reset_index(drop=True)
    qids = gold["question_id"].tolist()
    ans = gold["answers"].astype(str).str.strip().str[1].tolist()
    L, R = load_samples(args.llm), load_samples(args.rag)

    def correct(letters):
        return np.array([(v or DEFAULT_LETTER) == a for v, a in zip(letters, ans)])

    base = correct([vote(L[q]) for q in qids])
    print(f"{len(qids)} questions ({args.split}); llm={args.llm}; rag={args.rag}")
    print(f"{'policy':46s} {'acc':>6s} {'ctx':>6s} {'calls':>5s}   vs B0 vote: diff [95% CI] p")
    for name, f in POLICIES.items():
        out = [f(L[q], R[q]) for q in qids]
        ok = correct([o[0] for o in out])
        r = paired(base, ok)
        print(f"{name:46s} {ok.mean() * 100:5.1f}% {np.mean([o[2] for o in out]) * 100:5.1f}% "
              f"{np.mean([o[1] for o in out]):5.2f}   {r['diff'] * 100:+5.1f} "
              f"[{r['ci'][0] * 100:+5.1f}, {r['ci'][1] * 100:+5.1f}] p={r['p']:.3f}")

    split2 = np.array([not agree(L[q][:2]) for q in qids])
    rag = correct([vote(R[q]) for q in qids])
    print(f"\nB0 first two samples disagree: {split2.sum()} q; "
          f"B0 vote {base[split2].mean() * 100:.1f}%, RAG vote {rag[split2].mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
