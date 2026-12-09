"""Offline: C3b check (README 1.2) from two D1 logs of ../mmlu_rag2/evidence.py. No API call.

    python d1_compare.py NEW_D1.jsonl CONTROL_D1.jsonl

Rate = share of labelled questions with >= 1 passage labelled 2 (unlabelled questions left out, as in
../mmlu_bookrag/README.md 1.5). Paired exact McNemar test on questions labelled in both logs.
"""
import json
import sys

from scipy.stats import binomtest


def load(path):
    out = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        labels = r.get("labels")
        if labels and len(labels) == r.get("n_passages"):
            out[r["question_id"]] = 2 in labels
    return out


def main(new_path, ctl_path):
    new, ctl = load(new_path), load(ctl_path)
    rn, rc = sum(new.values()) / len(new), sum(ctl.values()) / len(ctl)
    both = sorted(set(new) & set(ctl))
    b = sum(new[q] and not ctl[q] for q in both)
    c = sum(ctl[q] and not new[q] for q in both)
    p = binomtest(b, b + c).pvalue if b + c else 1.0
    pn, pc = sum(new[q] for q in both) / len(both), sum(ctl[q] for q in both) / len(both)
    ok = not (pc - pn >= 0.05 or (pn < pc and p < 0.05))
    print(f"new {rn:.1%} (n={len(new)}), control {rc:.1%} (n={len(ctl)}); paired n={len(both)}: "
          f"{pn:.1%} vs {pc:.1%}, +{b}/-{c}, p={p:.3f} -> C3b {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
