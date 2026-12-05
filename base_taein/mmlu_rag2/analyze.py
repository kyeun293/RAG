"""Combine a run_gen.py log (and its salvage log) into votes within the 5-call limit and
compare with the dev B0 vote (mmlu_improved logs/b0_vote_t10_dev.jsonl) question by question.

Usage (from base_taein/mmlu_rag2/):
    python analyze.py logs/g_re-medium_vote_t10_dev.jsonl [more logs ...]

Designs per log (calls counted per question, never above 5):
- plain:   the run's own vote; truncated samples have no vote (3 calls).
- salvage: each truncated sample is replaced by its salvage answer (salvage.py), at most
           5 - n salvage calls in sample order; a truncated sample beyond that has no vote.
- all-rep / all-one: one combined salvage call per question (salvage.py --combined), its
           answer replacing every truncated sample (rep) or counted once (one); n + 1 calls.
gold and category are read only here, after answering.
"""
import json
import os
import sys
from collections import Counter
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_improved"))
from run_vote import MAX_LLM_CALLS, vote   # noqa: E402

B0_LOG = os.path.join(os.path.dirname(HERE), "mmlu_improved", "logs", "b0_vote_t10_dev.jsonl")


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["question_id"]: r for r in map(json.loads, f)}


def mcnemar_p(wins, losses):
    """Exact two-sided binomial test on discordant pairs."""
    n, k = wins + losses, min(wins, losses)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def salvage_votes(rec, salv):
    letters, calls = [], len(rec["samples"])
    for i, s in enumerate(rec["samples"]):
        if s["finish_reason"] != "length":
            letters.append(s["letter"])
        elif calls < MAX_LLM_CALLS and (rec["question_id"], i) in salv:
            letters.append(salv[(rec["question_id"], i)])
            calls += 1
    return letters, calls


def report(name, recs, letters_of, b0):
    right = {q: f"({vote(letters_of(r)[0]) or 'A'})" == r["gold"] for q, r in recs.items()}
    calls = [letters_of(r)[1] for r in recs.values()]
    wins = sum(right[q] and not b0[q]["correct"] for q in recs)
    losses = sum(b0[q]["correct"] and not right[q] for q in recs)
    cats = sorted({r["category"] for r in recs.values()})
    by_cat = " ".join(f"{c[:4]} {100 * sum(right[q] for q in recs if recs[q]['category'] == c) / sum(recs[q]['category'] == c for q in recs):.1f}"
                      for c in cats)
    print(f"  {name:8s} {100 * sum(right.values()) / len(recs):5.1f}%  vs B0 vote +{wins}/-{losses} "
          f"p={mcnemar_p(wins, losses):.3f}  calls mean {sum(calls) / len(calls):.2f} max {max(calls)}  | {by_cat}")


def main():
    b0 = load(B0_LOG)
    print(f"B0 vote (T=1.0, none): {100 * sum(r['correct'] for r in b0.values()) / len(b0):.1f}%  ({len(b0)} q)")
    for path in sys.argv[1:]:
        recs = load(path)
        samples = [s for r in recs.values() for s in r["samples"]]
        cut = sum(s["finish_reason"] == "length" for s in samples)
        print(f"{os.path.basename(path)}: {len(recs)} q, truncated {cut}/{len(samples)}, "
              f"errors {sum('error' in r for r in recs.values())}")
        sub = {q: b0[q] for q in recs}
        if len(recs) < len(b0):
            print(f"  (subset: B0 vote on these questions {100 * sum(r['correct'] for r in sub.values()) / len(sub):.1f}%)")
        report("plain", recs, lambda r: ([s["letter"] for s in r["samples"] if s["finish_reason"] != "length"],
                                         len(r["samples"])), b0)
        spath = os.path.splitext(path)[0] + ".salvage.jsonl"
        if os.path.exists(spath):
            rows = [r for r in map(json.loads, open(spath, encoding="utf-8")) if "error" not in r]
            salv = {(r["question_id"], r["sample"]): r["letter"] for r in rows}
            ok = Counter(f"({r['letter']})" == recs[r["question_id"]]["gold"] for r in rows)
            missing = cut - len(salv)
            print(f"  salvage answers: {len(salv)} (missing {missing}), acc {100 * ok[True] / max(1, len(rows)):.1f}%, "
                  f"unparsed {sum(r['letter'] is None for r in rows)}")
            report("salvage", recs, lambda r: salvage_votes(r, salv), b0)
        apath = os.path.splitext(path)[0] + ".salvage_all.jsonl"
        if os.path.exists(apath):
            comb = {r["question_id"]: r["letter"] for r in map(json.loads, open(apath, encoding="utf-8"))
                    if "error" not in r}
            need = sum(any(s["finish_reason"] == "length" for s in r["samples"]) for r in recs.values())
            print(f"  combined salvage: {len(comb)} questions (needed {need})")

            def combined(r, repeat):
                keep = [s["letter"] for s in r["samples"] if s["finish_reason"] != "length"]
                n_cut = len(r["samples"]) - len(keep)
                if not n_cut or r["question_id"] not in comb:
                    return keep, len(r["samples"])
                return keep + [comb[r["question_id"]]] * (n_cut if repeat else 1), len(r["samples"]) + 1
            report("all-rep", recs, lambda r: combined(r, True), b0)
            report("all-one", recs, lambda r: combined(r, False), b0)
        import glob
        for xpath in sorted(glob.glob(os.path.splitext(path)[0] + ".salvage_all_*.jsonl")):
            extra = xpath[len(os.path.splitext(path)[0] + ".salvage_all"):-len(".jsonl")]
            if True:
                comb = {r["question_id"]: r["letter"] for r in map(json.loads, open(xpath, encoding="utf-8"))
                        if "error" not in r}
                report("all-one" + extra, recs, lambda r: combined(r, False), b0)


if __name__ == "__main__":
    main()
