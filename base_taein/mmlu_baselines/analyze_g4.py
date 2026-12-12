"""G4 (reasoning low x4 + one combined salvage, all-one vote) vs G on dev 500 (no API calls).

    python analyze_g4.py

All-one vote as mmlu_rag2 analyze.py: answers of finished samples + one vote from the
combined salvage call when any sample was cut. Paired bootstrap 95% CI and exact McNemar
(mmlu_b1 compare.paired) against G, G rerun and the B0 votes of sc_domain.py.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sc_domain import BASE, LOGS, g_correct, load_samples, paired, row, vote   # noqa: E402

G4 = os.path.join(HERE, "logs", "g4_low_t10_dev")


def main():
    gold = pd.read_csv(os.path.join(BASE, "data", "mmlu_pro_subset.csv"), encoding="utf-8")
    split = pd.read_csv(os.path.join(BASE, "mmlu_improved", "splits", "split.csv"))
    dev = gold[gold["question_id"].isin(split.loc[split["split"] == "dev", "question_id"])]
    qids, cats = dev["question_id"].tolist(), dev["category"].to_numpy()
    ans = dict(zip(dev["question_id"], dev["answers"].str.strip().str[1]))

    with open(G4 + ".jsonl", encoding="utf-8") as f:
        recs = {r["question_id"]: r for r in map(json.loads, f)}
    with open(G4 + ".salvage_all.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    errors = [r["question_id"] for r in rows if "error" in r]
    comb = {r["question_id"]: r["letter"] for r in rows if "error" not in r}
    need = [q for q in qids if any(s["finish_reason"] == "length" for s in recs[q]["samples"])]
    cut = sum(s["finish_reason"] == "length" for q in qids for s in recs[q]["samples"])
    all_cut = sum(all(s["finish_reason"] == "length" for s in recs[q]["samples"]) for q in qids)
    print(f"G4: truncated samples {cut}/2000, questions with all 4 cut {all_cut}, "
          f"salvage needed {len(need)}, answered {sum(q in comb for q in need)}, errors {len(errors)}, "
          f"salvage unparsed {sum(comb.get(q) is None for q in need)}, "
          f"salvage cut {sum(r.get('finish_reason') == 'length' for r in rows)}")

    right, calls = [], []
    for q in qids:
        keep = [s["letter"] for s in recs[q]["samples"] if s["finish_reason"] != "length"]
        n = len(recs[q]["samples"])
        if len(keep) < n and q in comb:
            keep.append(comb[q])
            n += 1
        right.append((vote(keep) or "A") == ans[q])
        calls.append(n)
    g4 = np.array(right, dtype=float)
    assert max(calls) <= 5
    print(f"G4 accuracy {g4.mean() * 100:.1f}%  calls mean {np.mean(calls):.2f} max {max(calls)}")
    print("by category: " + " ".join(f"{c} {g4[cats == c].mean() * 100:.1f}" for c in sorted(set(cats))))

    base = g_correct(qids, ans)
    samples = load_samples([LOGS["B0-vote3"], os.path.join(HERE, "logs", "b0_extra2_t10_dev.jsonl")])
    base["B0-vote5"] = np.array([vote(samples[q]) == ans[q] for q in qids], dtype=float)
    print("\npaired (a -> G4)  n  acc_a  acc_b  diff  [95% CI]  only_a only_b")
    for tag in ("G", "G-rerun", "B0-vote5"):
        print(row(f"{tag}->G4", paired(base[tag], g4)))


if __name__ == "__main__":
    main()
