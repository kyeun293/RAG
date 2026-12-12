"""Results of the full evaluation (1,977 MMLU-Pro + 13 official sample questions). Gold / category read only here.

    python report.py LOGDIR [--out RESULTS_DIR]

Systems (same 3 reasoning samples in LOGDIR/g.jsonl, they differ only in the combined salvage call;
vote "all-one" as ../mmlu_bookrag_plus/compare_runs.py, no answer -> "A" as there):
  G      g.salvage_all.jsonl                (salvage reasoning none, no passages)
  G-min  g.salvage_all_eff-minimal.jsonl    (salvage reasoning minimal)
  Goe    g.salvage_all_ev.jsonl             (B1 per-option passages in the salvage call)
  E      e_g.salvage_all_ev.jsonl           (BookRAG per-option passages, front v5 plans)
A system whose salvage file is missing is skipped. Accuracy on all 1,977, dev 500, test 1,477
(split of ../mmlu_improved/splits/split.csv) and the 13 samples; paired exact McNemar between systems and
against the existing 1,977 runs B0 (yeeun, original and rerun) and B1-TW (../mmlu_b1).
Writes RESULTS_DIR/<system>_mmlu1977.csv and <system>_samples13.csv (question_id,responses) and
per_question.csv (letter and correctness of every system).
"""
import argparse
import json
import os
import sys
from itertools import combinations

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "mmlu_rag2"))
sys.path.insert(0, os.path.join(BASE, "mmlu_bookrag_plus"))
from analyze import mcnemar_p   # noqa: E402
from compare_runs import all_one  # noqa: E402

SYSTEMS = [("G", "g.jsonl", "g.salvage_all.jsonl"),
           ("G-min", "g.jsonl", "g.salvage_all_eff-minimal.jsonl"),
           ("Goe", "g.jsonl", "g.salvage_all_ev.jsonl"),
           ("E", "e_g.jsonl", "e_g.salvage_all_ev.jsonl")]
PROJECT = os.path.dirname(os.path.dirname(BASE))
OLD = {"B0": os.path.join(PROJECT, "RAG_yeeun/base_taein/openstax_BookRAG/logs/resp_mmlu_pro_full_llm.jsonl"),
       "B0-rerun": os.path.join(PROJECT, "RAG_yeeun/base_taein/openstax_BookRAG/logs/resp_mmlu_pro_full_llm_rerun1.jsonl"),
       "B1-TW": os.path.join(BASE, "mmlu_b1/logs/b1_tw.jsonl")}


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logdir")
    ap.add_argument("--input", default=os.path.join(HERE, "data", "full_ts13.csv"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)

    df = pd.read_csv(args.input, dtype=str)
    gold = dict(zip(df["question_id"], df["answers"]))
    cat = dict(zip(df["question_id"], df["category"]))
    split = pd.read_csv(os.path.join(BASE, "mmlu_improved/splits/split.csv"), dtype=str)
    part = dict(zip(split["question_id"], split["split"]))
    subsets = {"all1977": [q for q in df["question_id"] if cat[q] != "sample"]}
    subsets["dev500"] = [q for q in subsets["all1977"] if part.get(q) == "dev"]
    subsets["test1477"] = [q for q in subsets["all1977"] if part.get(q) == "test"]
    subsets["samples13"] = [q for q in df["question_id"] if cat[q] == "sample"]

    right, letters = {}, {}
    for name, log, salv in SYSTEMS:
        lp, sp = os.path.join(args.logdir, log), os.path.join(args.logdir, salv)
        if not (os.path.exists(lp) and os.path.exists(sp)):
            print(f"{name}: skipped (missing {lp if not os.path.exists(lp) else sp})")
            continue
        recs = {r["question_id"]: r for r in jl(lp)}
        srows = jl(sp)
        comb = {r["question_id"]: r["letter"] for r in srows if "error" not in r}
        need = [q for q, r in recs.items() if any(s["finish_reason"] == "length" for s in r["samples"])]
        missing_q = [q for q in df["question_id"] if q not in recs]
        errors = [q for q, r in recs.items() if "error" in r]
        let, calls, fallback = {}, [], 0
        for q, r in recs.items():
            keep = [s["letter"] for s in r["samples"] if s["finish_reason"] != "length"]
            if q in comb:
                keep = keep + [comb[q]]
            fallback += not any(x is not None for x in keep)
            let[q], c = all_one(r, comb)
            calls.append(c)
        samples = [s for r in recs.values() for s in r["samples"]]
        letters[name] = let
        right[name] = {q: f"({let[q]})" == gold[q] for q in let}
        accs = "  ".join(f"{k} {100 * sum(right[name][q] for q in v) / max(1, len(v)):.1f}% (n={len(v)})"
                         for k, v in subsets.items() if all(q in let for q in v))
        print(f"\n== {name}: {accs}")
        print(f"   questions {len(recs)}/{len(df)} (missing {len(missing_q)}), reasoning errors {len(errors)}, "
              f"truncated {sum(s['finish_reason'] == 'length' for s in samples)}/{len(samples)}, all-3-cut "
              f"{sum(all(s['finish_reason'] == 'length' for s in r['samples']) for r in recs.values())}, "
              f"unparsed finished samples {sum(s['finish_reason'] != 'length' and s['letter'] is None for s in samples)}")
        print(f"   salvage: needed {len(need)}, answered {len(set(comb) & set(need))}, errors "
              f"{sum('error' in r for r in srows)} rows, unparsed {sum(v is None for v in comb.values())}, "
              f"cut {sum(r.get('finish_reason') == 'length' for r in srows if 'error' not in r)}; "
              f"no vote -> 'A': {fallback}")
        print(f"   agent calls mean {sum(calls) / len(calls):.2f} max {max(calls)} (+1 front call = max {max(calls) + 1})")
        q77 = subsets["all1977"]
        print("   by category (1,977): " + "  ".join(
            f"{c} {100 * sum(right[name][q] for q in q77 if cat[q] == c) / sum(cat[q] == c for q in q77):.1f}"
            for c in sorted({cat[q] for q in q77})))
        for sub, fname in [("all1977", f"{name}_mmlu1977.csv"), ("samples13", f"{name}_samples13.csv")]:
            qs = subsets[sub]
            if all(q in let for q in qs):
                pd.DataFrame({"question_id": qs, "responses": [f"[ANSWER]: ({let[q]})" for q in qs]}).to_csv(
                    os.path.join(out, fname), index=False, encoding="utf-8")

    old = {}
    for name, path in OLD.items():
        if os.path.exists(path):
            recs = {r["question_id"]: r for r in jl(path)}
            old[name] = {q: f"({recs[q]['letter']})" == gold[q] for q in subsets["all1977"] if q in recs}
    print("\n== existing 1,977 runs: " + "  ".join(
        f"{n} {100 * sum(v.values()) / len(v):.1f}% (n={len(v)}; test1477 "
        f"{100 * sum(v[q] for q in subsets['test1477']) / len(subsets['test1477']):.1f}%)" for n, v in old.items()))

    print("\n== paired (row minus column system), exact McNemar")
    for sub in ["all1977", "test1477", "dev500"]:
        qs = subsets[sub]
        print(f"-- {sub}")
        new = [n for n in right if all(q in right[n] for q in qs)]
        pairs = list(combinations(new, 2)) + [(n, o) for n in new for o in old]
        for a, b in pairs:
            xa, xb = right[a], right.get(b, old.get(b))
            qq = [q for q in qs if q in xa and q in xb]
            w = sum(xa[q] and not xb[q] for q in qq)
            lo = sum(xb[q] and not xa[q] for q in qq)
            print(f"  {a} vs {b}: {100 * (w - lo) / len(qq):+.1f}%p  +{w}/-{lo}  p={mcnemar_p(w, lo):.3f}  (n={len(qq)})")

    rows = []
    for q in df["question_id"]:
        row = {"question_id": q, "category": cat[q], "split": part.get(q, "sample"), "gold": gold[q]}
        for n in letters:
            row[f"{n}_letter"], row[f"{n}_correct"] = letters[n].get(q), right[n].get(q)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "per_question.csv"), index=False, encoding="utf-8")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
