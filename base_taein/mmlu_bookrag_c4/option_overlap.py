"""Overlap of per-option passages between options (README section 3.1). No API call.

    python option_overlap.py --qids logs/qids_anycut_dev.txt a=logs/optret_a_dev.jsonl [c=logs/optret_c_dev.jsonl]

Per question, over the top-k (2) passages of every option:
  unique  = distinct chunks / (k x number of options)   (1 = all different)
  same1   = every option has the same top-1 chunk
  in A1   = share of distinct chunks that are in the A1 question-level context (logs/retr_front_v5_tw_dev.jsonl)
B1 = the per-option passages of the 76.6% run (../mmlu_rag2/logs/g_re-low_vote_t10_dev.option_hits.jsonl).
Prints the decision of the rule fixed in README 3.1 as the last line: DECISION a | NEED c | DECISION c.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B1 = os.path.join(os.path.dirname(HERE), "mmlu_rag2", "logs", "g_re-low_vote_t10_dev.option_hits.jsonl")
A1 = os.path.join(HERE, "logs", "retr_front_v5_tw_dev.jsonl")


def stats(hits_by_q, qids, k, a1=None):
    uniq, same1, ina1 = [], [], []
    for q in qids:
        per = hits_by_q[q]
        ids = [[(h["kb"], h["chunk_id"]) for h in hs[:k]] for hs in per.values()]
        distinct = {x for hs in ids for x in hs}
        uniq.append(len(distinct) / (k * len(ids)))
        same1.append(len({hs[0] for hs in ids if hs}) == 1)
        if a1 is not None:
            ina1.append(len(distinct & a1[q]) / len(distinct))
    return np.mean(uniq), np.mean(same1), (np.mean(ina1) if a1 is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qids", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("runs", nargs="+", help="NAME=optret log")
    args = ap.parse_args()
    qids = [q.strip() for q in open(args.qids, encoding="utf-8") if q.strip()]
    b1 = {r["question_id"]: r["hits"] for r in map(json.loads, open(B1, encoding="utf-8"))}
    a1 = {r["question_id"]: {(h["kb"], h["chunk_id"]) for h in r["retrieved"]}
          for r in map(json.loads, open(A1, encoding="utf-8"))}
    res = {"B1": stats(b1, qids, args.k)}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        recs = {r["question_id"]: r["hits"] for r in map(json.loads, open(path, encoding="utf-8")) if "error" not in r}
        assert all(q in recs for q in qids), f"{path} lacks questions"
        res[name] = stats(recs, qids, args.k, a1)
    print(f"{len(qids)} questions, top-{args.k} per option")
    print(f"{'run':4s} {'unique':>7s} {'same top-1':>11s} {'in A1 ctx':>10s}")
    for name, (u, s, i) in res.items():
        print(f"{name:4s} {100 * u:6.1f}% {100 * s:10.1f}% " + (f"{100 * i:9.1f}%" if i is not None else "        –"))
    u_b1 = res["B1"][0]
    if "a" in res and "c" not in res:
        print("DECISION a" if res["a"][0] > u_b1 - 0.10 else "NEED c")
    elif "a" in res and "c" in res:
        if res["a"][0] > u_b1 - 0.10:
            print("DECISION a")
        else:
            print("DECISION c" if res["c"][0] >= res["a"][0] + 0.10 else "DECISION a")


if __name__ == "__main__":
    main()
