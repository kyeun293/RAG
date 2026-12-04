"""Offline similarity gate: use the context vote only when retrieval looks relevant.

    python gate_vote.py --split dev --llm logs/b0_vote_t10_dev.jsonl --rag logs/b1tw_vote_t10_dev.jsonl

For each question, if the top-1 retrieval score in the rag log is below tau, the answer is
the no-context (B0 prompt) vote from the llm log; otherwise it is the context vote from the
rag log. A question below tau would get exactly the B0 prompt in a real run, so no new LLM
call is needed. Thresholds are fixed before scoring: quantiles of the top-1 score over the
chosen split (no gold used), or absolute values via --tau (use these on test). Gold answers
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


def load_log(path):
    with open(path, encoding="utf-8") as f:
        return {str(r["question_id"]): r for r in map(json.loads, filter(str.strip, f))}


def fmt(r):
    return f"{r['diff'] * 100:+5.1f} [{r['ci'][0] * 100:+5.1f}, {r['ci'][1] * 100:+5.1f}] p={r['p']:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="run_vote.py log, --mode llm")
    ap.add_argument("--rag", required=True, help="run_vote.py log, --mode rag (with retrieval scores)")
    ap.add_argument("--quantiles", default="0.25,0.5,0.75,0.9", help="tau = these quantiles of top-1 score")
    ap.add_argument("--tau", default=None, help="absolute thresholds, comma-separated (overrides --quantiles)")
    ap.add_argument("--input", default=os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    args = ap.parse_args()

    gold = pd.read_csv(args.input, encoding="utf-8")
    gold["question_id"] = gold["question_id"].astype(str)
    if args.split != "all":
        split = pd.read_csv(SPLIT_CSV, dtype=str)
        keep = set(split.loc[split["split"] == args.split, "question_id"])
        gold = gold[gold["question_id"].isin(keep)].reset_index(drop=True)
    qids, cats = gold["question_id"].tolist(), gold["category"].to_numpy()
    ans = gold["answers"].astype(str).str.strip().str[1].tolist()
    L, R = load_log(args.llm), load_log(args.rag)

    top1 = np.array([max(x["score"] for x in R[q]["retrieved"]) for q in qids])
    v_llm = [vote([s["letter"] for s in L[q]["samples"]]) or DEFAULT_LETTER for q in qids]
    v_rag = [vote([s["letter"] for s in R[q]["samples"]]) or DEFAULT_LETTER for q in qids]
    ok_llm = np.array([v == a for v, a in zip(v_llm, ans)])
    ok_rag = np.array([v == a for v, a in zip(v_rag, ans)])

    if args.tau:
        taus = [float(t) for t in args.tau.split(",")]
    else:
        taus = [float(np.quantile(top1, float(p))) for p in args.quantiles.split(",")]
    taus = [-np.inf] + taus + [np.inf]

    names = sorted(set(cats))
    print(f"{len(qids)} questions ({args.split}); llm={args.llm}; rag={args.rag}")
    print(f"{'tau':>7s} {'no-ctx':>6s} {'all':>6s} " + " ".join(f"{c[:6]:>6s}" for c in names)
          + "   vs llm vote: diff [95% CI] p        vs rag vote: diff [95% CI] p")
    for t in taus:
        no_ctx = top1 < t
        ok = np.where(no_ctx, ok_llm, ok_rag)
        label = "rag" if t == -np.inf else "llm" if t == np.inf else f"{t:.4f}"
        print(f"{label:>7s} {no_ctx.mean() * 100:5.1f}% {ok.mean() * 100:5.1f}% "
              + " ".join(f"{ok[cats == c].mean() * 100:5.1f}%" for c in names)
              + f"   {fmt(paired(ok_llm, ok))}   {fmt(paired(ok_rag, ok))}")

    # Does context help more when retrieval scores are high? (descriptive, per top-1 quartile)
    edges = np.quantile(top1, [0, 0.25, 0.5, 0.75, 1])
    bins = np.clip(np.searchsorted(edges, top1, side="right") - 1, 0, 3)
    print("\ntop-1 quartile: n, llm vote, rag vote, rag - llm")
    for b in range(4):
        m = bins == b
        print(f"  Q{b + 1} [{edges[b]:.4f}, {edges[b + 1]:.4f}] {m.sum():4d} "
              f"{ok_llm[m].mean() * 100:5.1f}% {ok_rag[m].mean() * 100:5.1f}% "
              f"{(ok_rag[m].mean() - ok_llm[m].mean()) * 100:+5.1f}")


if __name__ == "__main__":
    main()
