"""Paired comparison of G-style runs (reasoning samples + combined salvage counted once, "all-one" of
../mmlu_rag2/analyze.py) on the same questions.

    python compare_runs.py G=../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl HyDE=logs/hyde_re-low_vote_t10_dev.jsonl

NAME=LOG[:SALVAGE]; the salvage file defaults to <log stem>.salvage_all.jsonl.
Prints accuracy, field accuracy, truncation and calls per run, then every pair: +wins/-losses and the
exact McNemar p. --extra-calls NAME=K adds K calls per question (Formulator, evaluator) to the call count.
gold and category are read only here.
"""
import json
import os
import sys
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_rag2"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_improved"))
from analyze import load, mcnemar_p   # noqa: E402
from run_vote import vote             # noqa: E402


def all_one(rec, comb):
    keep = [s["letter"] for s in rec["samples"] if s["finish_reason"] != "length"]
    calls = len(rec["samples"])
    if len(keep) < calls and rec["question_id"] in comb:
        keep.append(comb[rec["question_id"]])
        calls += 1
    return vote(keep) or "A", calls


def main():
    extra = dict(a.split("=", 1)[1].split(":") for a in sys.argv[1:] if a.startswith("--extra-calls="))
    extra = {k: int(v) for k, v in extra.items()}
    runs = []
    for a in sys.argv[1:]:
        if a.startswith("--extra-calls="):
            continue
        name, spec = a.split("=", 1)
        log, _, salv = spec.partition(":")
        salv = salv or os.path.splitext(log)[0] + ".salvage_all.jsonl"
        recs = load(log)
        comb = {r["question_id"]: r["letter"] for r in map(json.loads, open(salv, encoding="utf-8")) if "error" not in r}
        need = [q for q, r in recs.items() if any(s["finish_reason"] == "length" for s in r["samples"])]
        right, calls = {}, []
        for q, r in recs.items():
            letter, c = all_one(r, comb)
            right[q] = f"({letter})" == r["gold"]
            calls.append(c)
        samples = [s for r in recs.values() for s in r["samples"]]
        runs.append((name, recs, right))
        cats = sorted({r["category"] for r in recs.values()})
        by_cat = " ".join(f"{c[:4]} {100 * sum(right[q] for q in recs if recs[q]['category'] == c) / sum(recs[q]['category'] == c for q in recs):.1f}"
                          for c in cats)
        e = extra.get(name, 0)
        print(f"{name:14s} {100 * sum(right.values()) / len(right):5.1f}%  n={len(right)}  truncated "
              f"{sum(s['finish_reason'] == 'length' for s in samples)}/{len(samples)}  all-cut "
              f"{sum(all(s['finish_reason'] == 'length' for s in r['samples']) for r in recs.values())}  "
              f"salvage {len(set(comb) & set(need))}/{len(need)}  calls mean {sum(calls) / len(calls) + e:.2f} "
              f"max {max(calls) + e}  errors {sum('error' in r for r in recs.values())} | {by_cat}")
    for (na, ra, xa), (nb, rb, xb) in combinations(runs, 2):
        qs = set(xa) & set(xb)
        w = sum(xa[q] and not xb[q] for q in qs)
        lo = sum(xb[q] and not xa[q] for q in qs)
        print(f"  {na} vs {nb}: {100 * (w - lo) / len(qs):+.1f}%p  +{w}/-{lo}  p={mcnemar_p(w, lo):.3f}  (n={len(qs)})")


if __name__ == "__main__":
    main()
