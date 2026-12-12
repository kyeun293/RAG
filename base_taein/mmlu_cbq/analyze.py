"""Votes, policies and paired comparisons for the mmlu_cbq dev runs (no API call).

    python analyze.py > results/analyze_dev.out

Policies (README section 0), per arm with Call 1 letter c1 and Call 2-5 letters s2..s5:
    C1   Call 1 alone
    P4   vote(c1, s2, s3, s4)                      4 calls
    P4+  P4, but if the top count is tied or a vote is unparsed, vote(c1, s2..s5)   4-5 calls
    P5   vote(c1, s2..s5)                          5 calls
    R3   vote(s2, s3, s4)  (no Call 1 vote; Call 1 still made the queries)
    R4   vote(s2..s5)
Vote = most frequent parsed letter, ties to the first to appear (mmlu_improved run_vote.vote);
no parsed letter -> "A". Weighted: Call 1 weight w, others 1, same tie rule.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "mmlu_baselines"))
from sc_domain import LOGS, SC_LOGS, g_correct, holm, load_samples, paired, row, vote  # noqa: E402

LOG = os.path.join(HERE, "logs")
ARMS = ["hq", "cb", "h0", "dq", "d0"]
NAMES = {"hq": "HQ", "cb": "CB", "h0": "H0", "dq": "DQ", "d0": "D0"}
DOMAINS = ["business", "history", "law", "philosophy", "psychology"]


def wvote(letters, weights):
    score, first = {}, {}
    for i, (x, w) in enumerate(zip(letters, weights)):
        if x is not None:
            score[x] = score.get(x, 0) + w
            first.setdefault(x, i)
    if not score:
        return None
    top = max(score.values())
    return min((first[x], x) for x in score if abs(score[x] - top) < 1e-9)[1]


def p4plus(c1, s):
    four = [c1] + s[:3]
    parsed = [x for x in four if x is not None]
    counts = Counter(parsed)
    tops = [x for x in counts if counts[x] == max(counts.values())] if counts else []
    if len(parsed) == 4 and len(tops) == 1:
        return tops[0], 4
    return vote([c1] + s[:4]), 5


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["question_id"]: r for r in map(json.loads, f)}


def main():
    gold = pd.read_csv(os.path.join(BASE, "data", "mmlu_pro_subset.csv"), encoding="utf-8")
    gold["question_id"] = gold["question_id"].astype(str)
    ans = dict(zip(gold["question_id"], gold["answers"].str.strip("()")))
    cat = dict(zip(gold["question_id"], gold["category"]))
    call1 = load(os.path.join(LOG, "call1_dev.jsonl"))
    qids = list(call1)
    assert len(qids) == 500
    runs = {a: load(os.path.join(LOG, f"{a}_dev.jsonl")) for a in ARMS
            if os.path.exists(os.path.join(LOG, f"{a}_dev.jsonl"))}

    # ---- run health
    print("== run health")
    c1 = {q: call1[q].get("letter") for q in qids}
    print(f"call1: errors {sum('error' in call1[q] for q in qids)}, unparsed answer "
          f"{sum(c1[q] is None for q in qids)}, no queries {sum(not call1[q]['queries_ok'] for q in qids)}, "
          f"queries/q {np.mean([len(call1[q]['queries']) for q in qids]):.2f}, "
          f"max api_attempts {max(call1[q]['api_attempts'] for q in qids)}")
    for a, r in runs.items():
        assert set(r) == set(qids), a
        print(f"{NAMES[a]}: errors {sum('error' in r[q] for q in qids)}, samples "
              f"{sum(len(r[q]['samples']) for q in qids)}, unparsed "
              f"{sum(s['letter'] is None for q in qids for s in r[q]['samples'])}, max api_attempts "
              f"{max(s['api_attempts'] for q in qids for s in r[q]['samples'])}")
        assert all(len(r[q]["samples"]) == 4 and "error" not in r[q] for q in qids), a

    # ---- retrieval stats
    ret = load(os.path.join(LOG, "retrieval_dev.jsonl"))
    print("\n== retrieval (top-5): wiki share, overlap with D0 (= B1 retrieval) top-5")
    for a in ["hq", "h0", "dq", "d0"]:
        wiki = np.mean([sum(h["kb"] == "wiki" for h in ret[q][a]) / 5 for q in qids])
        ov = np.mean([len({(h["kb"], h["chunk_id"]) for h in ret[q][a]} &
                          {(h["kb"], h["chunk_id"]) for h in ret[q]["d0"]}) for q in qids])
        print(f"{NAMES[a]}: wiki {wiki * 100:.1f}%, mean overlap with D0 {ov:.2f}/5")
    b1 = load(LOGS["B1-TW-vote3"])
    same = np.mean([len({(h["kb"], h["chunk_id"]) for h in ret[q]["d0"]} &
                        {(h["kb"], h["chunk_id"]) for h in b1[q]["retrieved"]}) for q in qids])
    print(f"D0 vs 12/04 B1-TW retrieval: mean overlap {same:.2f}/5")

    # ---- accuracy per policy
    correct = {}
    calls = {}
    c1_right = np.array([(c1[q] or "A") == ans[q] for q in qids], float)
    correct["C1"] = c1_right
    for a, r in runs.items():
        s = {q: [x["letter"] for x in r[q]["samples"]] for q in qids}
        n = NAMES[a]
        pol = {"P4": lambda q: vote([c1[q]] + s[q][:3]),
               "P5": lambda q: vote([c1[q]] + s[q]),
               "R3": lambda q: vote(s[q][:3]),
               "R4": lambda q: vote(s[q]),
               "first": lambda q: s[q][0]}
        for p, f in pol.items():
            correct[f"{n}-{p}"] = np.array([(f(q) or "A") == ans[q] for q in qids], float)
        pp = {q: p4plus(c1[q], s[q]) for q in qids}
        correct[f"{n}-P4+"] = np.array([(pp[q][0] or "A") == ans[q] for q in qids], float)
        calls[n] = np.mean([pp[q][1] for q in qids])          # LLM calls incl. Call 1
        for w in [0, 0.5, 1, 1.5, 2, 3]:
            correct[f"{n}-w{w}"] = np.array(
                [(wvote([c1[q]] + s[q][:3], [w, 1, 1, 1]) or "A") == ans[q] for q in qids], float)

    print("\n== accuracy (dev 500), %  [single-sample = Call 2 alone]")
    print(f"Call 1 alone: {c1_right.mean() * 100:.1f}")
    print(f"{'arm':4s} {'Call2':>6s} {'R3':>6s} {'R4':>6s} {'P4':>6s} {'P4+':>6s} {'P5':>6s}  calls(P4+)")
    for a in runs:
        n = NAMES[a]
        vals = [correct[f"{n}-{p}"].mean() * 100 for p in ["first", "R3", "R4", "P4", "P4+", "P5"]]
        print(f"{n:4s} " + " ".join(f"{v:6.1f}" for v in vals) + f"  {calls[n]:.2f}")

    print("\n== Call 1 weight in P4 (dev-tuned, optimistic)")
    for a in runs:
        n = NAMES[a]
        print(f"{n}: " + "  ".join(f"w={w}: {correct[f'{n}-w{w}'].mean() * 100:.1f}"
                                   for w in [0, 0.5, 1, 1.5, 2, 3]))

    # ---- references
    ref = g_correct(qids, ans)
    sc = load_samples(SC_LOGS)
    ref["B0-vote3"] = np.array([(vote(sc[q][:3]) or "A") == ans[q] for q in qids], float)
    ref["B0-vote5"] = np.array([(vote(sc[q][:5]) or "A") == ans[q] for q in qids], float)
    b1v = load(LOGS["B1-TW-vote3"])
    ref["B1-TW-vote3"] = np.array([b1v[q]["letter"] == ans[q] for q in qids], float)
    print("\n== references (dev 500): " + ", ".join(f"{k} {v.mean() * 100:.1f}" for k, v in ref.items()))

    # ---- paired comparisons
    def cmp(title, pairs):
        print(f"\n== {title}")
        print(f"{'a -> b':28s} {'n':>4s} {'a':>6s} {'b':>6s} {'diff':>6s} [95% CI]   a-only b-only")
        for a, b in pairs:
            ca = correct.get(a, ref.get(a))
            cb_ = correct.get(b, ref.get(b))
            print(row(f"{a} -> {b}"[:28].ljust(28), paired(ca, cb_)))

    have = [NAMES[a] for a in runs]
    if {"HQ", "CB"} <= set(have):
        cmp("main (pre-specified): CB -> HQ, policy P4+",
            [("CB-P4+", "HQ-P4+")])
        cmp("CB -> HQ, other policies",
            [(f"CB-{p}", f"HQ-{p}") for p in ["first", "R3", "R4", "P4", "P5"]])
    cmp("structure parts (P4+)",
        [(f"{x}-P4+", f"{y}-P4+") for x, y in [("H0", "HQ"), ("DQ", "HQ"), ("D0", "H0"), ("D0", "DQ"),
                                                ("D0", "HQ"), ("CB", "D0"), ("CB", "H0"), ("CB", "DQ")]
         if x in have and y in have])
    cmp("Call 1 vote: R3 -> P4, R4 -> P5 (same arm)",
        [(f"{n}-R3", f"{n}-P4") for n in have] + [(f"{n}-R4", f"{n}-P5") for n in have])
    cmp("Call 1 alone vs closed-book single sample",
        [("CB-first", "C1")] if "CB" in have else [])
    cmp("references -> HQ-P4+ / CB-P4+",
        [(r_, f"{n}-P4+") for n in ["HQ", "CB"] if n in have
         for r_ in ["B0-vote3", "B0-vote5", "B1-TW-vote3", "G", "G-rerun"]])
    if "D0" in have:
        cmp("D0 rerun vs 12/04 B1-TW vote3 (same retrieval and prompt, Call 2-4 vote)",
            [("B1-TW-vote3", "D0-R3")])

    # ---- per domain, HQ vs CB
    if {"HQ", "CB"} <= set(have):
        print("\n== per domain, CB-P4+ -> HQ-P4+ (Holm over 5 domains)")
        res = []
        for d in DOMAINS:
            idx = [i for i, q in enumerate(qids) if cat[q] == d]
            res.append(paired(correct["CB-P4+"][idx], correct["HQ-P4+"][idx]))
        for d, r_, ph in zip(DOMAINS, res, holm([r_["p"] for r_ in res])):
            print(row(d.ljust(28), r_, ph))
        print("\n== per domain accuracy (P4+): " + "  ".join(DOMAINS))
        for n in have:
            print(f"{n}: " + " ".join(f"{correct[f'{n}-P4+'][[i for i, q in enumerate(qids) if cat[q] == d]].mean() * 100:5.1f}"
                                      for d in DOMAINS))


if __name__ == "__main__":
    main()
