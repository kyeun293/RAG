"""Closed-book baselines on dev 500 (offline, no API calls).

    python sc_domain.py

1. Self-consistency curve: B0 prompt (reasoning_effort none, T=1.0) samples 1-3 from
   mmlu_improved b0_vote_t10_dev + samples 4-5 from logs/b0_extra2_t10_dev. Vote of the
   first k samples (k=1..5), and the mean over all C(5,k) subsets of the 5 samples.
   Vote rule = mmlu_improved run_vote.vote (unparsed samples skipped, ties -> first seen).
2. Closed-book vs naive RAG per category, paired (bootstrap 95% CI, exact McNemar,
   Holm over the 5 categories):
   - B0 1x (yeeun --mode llm, T=0) vs B1-TW 1x (mmlu_b1, T=0)
   - B0 vote3 vs B1-TW vote3 (mmlu_improved, T=1.0)
   - B0 1x vs B0 rerun 1x (same system twice: run-to-run noise reference)
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "mmlu_b1"))
sys.path.insert(0, os.path.join(BASE, "mmlu_improved"))
from compare import load_letters, paired          # noqa: E402  (mmlu_b1)

YEEUN = "/home/airlab/nlp_rag_project/RAG_yeeun/base_taein/openstax_BookRAG/logs"
LOGS = {
    "B0": f"{YEEUN}/resp_mmlu_pro_full_llm.jsonl",
    "B0-rerun": f"{YEEUN}/resp_mmlu_pro_full_llm_rerun1.jsonl",
    "B1-TW": os.path.join(BASE, "mmlu_b1", "logs", "b1_tw.jsonl"),
    "B0-vote3": os.path.join(BASE, "mmlu_improved", "logs", "b0_vote_t10_dev.jsonl"),
    "B1-TW-vote3": os.path.join(BASE, "mmlu_improved", "logs", "b1tw_vote_t10_dev.jsonl"),
}
SC_LOGS = [LOGS["B0-vote3"], os.path.join(HERE, "logs", "b0_extra2_t10_dev.jsonl")]


def vote(letters):
    """Same rule as mmlu_improved run_vote.vote (copied to avoid importing its API client)."""
    parsed = [x for x in letters if x is not None]
    if not parsed:
        return None
    counts = {x: parsed.count(x) for x in parsed}
    top = max(counts.values())
    return next(x for x in parsed if counts[x] == top)


def holm(ps):
    order = np.argsort(ps)
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def load_samples(paths):
    """question_id -> list of sample letters, concatenated over the logs in order."""
    out = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                assert "error" not in rec, (path, rec["question_id"])
                out.setdefault(rec["question_id"], []).extend(s["letter"] for s in rec["samples"])
    return out


def g_correct(qids, ans):
    """Closed-book G (reasoning low x3 + one combined salvage call, all-one vote), as in
    mmlu_rag2 analyze.py; the first salvage run and its rerun."""
    base = os.path.join(BASE, "mmlu_rag2", "logs", "g_re-low_vote_t10_dev")
    with open(base + ".jsonl", encoding="utf-8") as f:
        recs = {r["question_id"]: r for r in map(json.loads, f)}
    out = {}
    for tag, suffix in [("G", ".salvage_all"), ("G-rerun", ".salvage_all_rerun")]:
        with open(base + suffix + ".jsonl", encoding="utf-8") as f:
            comb = {r["question_id"]: r["letter"] for r in map(json.loads, f) if "error" not in r}
        right = []
        for q in qids:
            r = recs[q]
            keep = [s["letter"] for s in r["samples"] if s["finish_reason"] != "length"]
            if len(keep) < len(r["samples"]) and q in comb:
                keep.append(comb[q])
            right.append((vote(keep) or "A") == ans[q])
        out[tag] = np.array(right, dtype=float)
    return out


def row(name, r, p_holm=None):
    s = (f"{name:12s} {r['n']:4d} {r['acc_a'] * 100:6.1f} {r['acc_b'] * 100:6.1f} "
         f"{r['diff'] * 100:+6.1f} [{r['ci'][0] * 100:+5.1f}, {r['ci'][1] * 100:+5.1f}] "
         f"{r['only_a']:4d} {r['only_b']:4d}  p={r['p']:.3f}")
    return s + (f"  Holm p={p_holm:.3f}" if p_holm is not None else "")


def main():
    gold = pd.read_csv(os.path.join(BASE, "data", "mmlu_pro_subset.csv"), encoding="utf-8")
    split = pd.read_csv(os.path.join(BASE, "mmlu_improved", "splits", "split.csv"))
    dev = gold[gold["question_id"].isin(split.loc[split["split"] == "dev", "question_id"])]
    qids, cats = dev["question_id"].tolist(), dev["category"].to_numpy()
    ans = dict(zip(dev["question_id"], dev["answers"].str.strip().str[1]))
    print(f"dev questions: {len(qids)}")

    # 1. self-consistency curve
    samples = load_samples(SC_LOGS)
    assert all(len(samples[q]) == 5 for q in qids)
    unparsed = sum(x is None for q in qids for x in samples[q])
    print(f"\n== 1. B0 self-consistency, T=1.0 (5 samples/question, unparsed samples {unparsed}/2500)")
    first_k = {}
    for k in range(1, 6):
        first_k[k] = np.array([vote(samples[q][:k]) == ans[q] for q in qids], dtype=float)
        subs = list(itertools.combinations(range(5), k))
        mean_sub = np.mean([[vote([samples[q][i] for i in s]) == ans[q] for q in qids] for s in subs])
        print(f"N={k}: first {k} samples {first_k[k].mean() * 100:5.1f}%  "
              f"mean over {len(subs):2d} subsets {mean_sub * 100:5.1f}%")
    each = [np.mean([samples[q][i] == ans[q] for q in qids]) * 100 for i in range(5)]
    print("single-sample accuracy by sample index:", " ".join(f"{x:.1f}" for x in each))
    oracle = np.mean([ans[q] in samples[q] for q in qids]) * 100
    print(f"oracle (any of 5 correct): {oracle:.1f}%")
    b0 = load_letters(LOGS["B0"])
    b0_dev = np.array([b0[q] == ans[q] for q in qids], dtype=float)
    print("\npaired (a -> b)  n  acc_a  acc_b  diff  [95% CI]  only_a only_b")
    for (na, a), (nb, b) in [(("B0 1x T=0", b0_dev), ("vote3", first_k[3])),
                             (("B0 1x T=0", b0_dev), ("vote5", first_k[5])),
                             (("sample1", first_k[1]), ("vote3", first_k[3])),
                             (("sample1", first_k[1]), ("vote5", first_k[5])),
                             (("vote3", first_k[3]), ("vote4", first_k[4])),
                             (("vote3", first_k[3]), ("vote5", first_k[5]))]:
        print(row(f"{na}->{nb}", paired(a, b)))
    for tag, g in g_correct(qids, ans).items():
        print(row(f"vote5->{tag}", paired(first_k[5], g)))
    for k in (1, 3, 5):
        by = " ".join(f"{c} {first_k[k][cats == c].mean() * 100:.1f}" for c in sorted(set(cats)))
        print(f"N={k} by category: {by}")

    # 2. closed-book vs naive RAG per category
    print("\n== 2. closed-book (a) vs naive RAG (b) per category, dev")
    for name_a, name_b in [("B0", "B1-TW"), ("B0-vote3", "B1-TW-vote3"), ("B0", "B0-rerun")]:
        la, lb = load_letters(LOGS[name_a]), load_letters(LOGS[name_b])
        ca = np.array([la[q] == ans[q] for q in qids], dtype=float)
        cb = np.array([lb[q] == ans[q] for q in qids], dtype=float)
        print(f"\n{name_a} -> {name_b}\ngroup          n  acc_a  acc_b  diff  [95% CI]  only_a only_b")
        print(row("all", paired(ca, cb)))
        res = [(c, paired(ca[cats == c], cb[cats == c])) for c in sorted(set(cats))]
        for (c, r), ph in zip(res, holm([r["p"] for _, r in res])):
            print(row(c, r, ph))


if __name__ == "__main__":
    main()
