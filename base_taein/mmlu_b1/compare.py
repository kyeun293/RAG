"""Paired comparison of two runs on the same questions (e.g. B0 vs B1-T).

    python compare.py --gold ../data/mmlu_pro_subset.csv \
        --a B0=path/to/resp_mmlu_pro_full_llm.jsonl --b B1-T=logs/b1_t.jsonl

Reads the `question_id` and `letter` of each jsonl record (the format written by
base_taein run.py, yeeun openstax_BookRAG/run.py and this folder's run.py) and
scores them against the gold CSV by question_id. Reports accuracy, the difference
with a paired bootstrap 95% CI, and an exact McNemar test, overall and per category.
"""
import argparse
import json
import math

import numpy as np
import pandas as pd


def load_letters(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[str(rec["question_id"])] = rec["letter"]
    return out


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (binomial test on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(a, b, n_boot=10000, seed=0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    only_b = int(((b == 1) & (a == 0)).sum())
    only_a = int(((a == 1) & (b == 0)).sum())
    return {"n": len(a), "acc_a": a.mean(), "acc_b": b.mean(), "diff": b.mean() - a.mean(),
            "ci": (lo, hi), "only_a": only_a, "only_b": only_b, "p": mcnemar_exact(only_a, only_b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, help="CSV with question_id, answers[, category]")
    ap.add_argument("--a", required=True, help="NAME=log.jsonl (baseline)")
    ap.add_argument("--b", required=True, help="NAME=log.jsonl (compared run)")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    gold = pd.read_csv(args.gold, encoding="utf-8")
    gold["question_id"] = gold["question_id"].astype(str)
    (name_a, path_a), (name_b, path_b) = (x.split("=", 1) for x in (args.a, args.b))
    la, lb = load_letters(path_a), load_letters(path_b)
    missing = [q for q in gold["question_id"] if q not in la or q not in lb]
    if missing:
        raise SystemExit(f"{len(missing)} gold questions missing from a log, e.g. {missing[:3]}")
    ans = gold["answers"].astype(str).str.strip()
    ca = [f"({la[q]})" == g for q, g in zip(gold["question_id"], ans)]
    cb = [f"({lb[q]})" == g for q, g in zip(gold["question_id"], ans)]

    groups = [("all", np.ones(len(gold), dtype=bool))]
    if "category" in gold.columns:
        groups += [(c, (gold["category"] == c).to_numpy()) for c in sorted(gold["category"].unique())]
    print(f"{'group':12s} {'n':>5s} {name_a:>8s} {name_b:>8s} {'diff':>7s}  {'95% CI':>17s}  "
          f"{'only_a':>6s} {'only_b':>6s} {'McNemar p':>9s}")
    for name, mask in groups:
        r = paired(np.array(ca)[mask], np.array(cb)[mask], args.n_boot)
        print(f"{name:12s} {r['n']:5d} {r['acc_a'] * 100:7.1f}% {r['acc_b'] * 100:7.1f}% "
              f"{r['diff'] * 100:+6.1f}  [{r['ci'][0] * 100:+6.1f}, {r['ci'][1] * 100:+6.1f}]  "
              f"{r['only_a']:6d} {r['only_b']:6d} {r['p']:9.4f}")


if __name__ == "__main__":
    main()
