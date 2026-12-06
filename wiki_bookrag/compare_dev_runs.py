"""Compare run.py logs on the same labelled input: answer accuracy, gold-domain inclusion, retrieval time.

  py compare_dev_runs.py --input dev300.csv logs/dev_formulator.jsonl logs/dev_router_top1.jsonl ...
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def load(path):
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[r["question_id"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="dev300.csv")
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    df = pd.read_csv(args.input, encoding="utf-8")
    ids = df["question_id"].astype(str).tolist()
    gold_ans = dict(zip(ids, df["answers"].astype(str).str.strip()))
    gold_dom = dict(zip(ids, df["category"].str.lower()))

    rows, per_dom, correct = [], {}, {}
    for path in args.logs:
        name = os.path.splitext(os.path.basename(path))[0]
        recs = load(path)
        ok, inc, ndom, rsec, calls = [], [], [], [], []
        for q in ids:
            r = recs.get(q)
            if r is None:
                continue
            ok.append(f"({r['letter']})" == gold_ans[q])
            t = r.get("trace") or {}
            used = [d.lower() for d in (t.get("domains_used") or [])]
            inc.append(gold_dom[q] in used)
            ndom.append(len(used))
            if "retrieve_sec" in t:
                rsec.append(t["retrieve_sec"])
            calls.append(r["llm_calls"])
        correct[name] = {q: f"({recs[q]['letter']})" == gold_ans[q] for q in ids if q in recs}
        rows.append(dict(run=name, n=len(ok), acc=np.mean(ok), gold_domain_searched=np.mean(inc),
                         avg_domains=np.mean(ndom), retrieve_sec=np.mean(rsec) if rsec else np.nan,
                         calls_mean=np.mean(calls), calls_max=max(calls)))
        s = pd.Series(ok, index=[q for q in ids if q in recs])
        per_dom[name] = s.groupby(s.index.map(gold_dom)).mean()

    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\n[accuracy by domain]")
    print(pd.DataFrame(per_dom).round(3).to_string())

    base = list(correct)[0]
    print(f"\n[question-level change vs {base}]  (+ fixed / - broken)")
    for name in list(correct)[1:]:
        common = [q for q in correct[base] if q in correct[name]]
        fixed = sum(correct[name][q] and not correct[base][q] for q in common)
        broke = sum(correct[base][q] and not correct[name][q] for q in common)
        print(f"  {name:22s} +{fixed} / -{broke}  (net {fixed - broke:+d} of {len(common)})")


if __name__ == "__main__":
    main()
