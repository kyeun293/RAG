"""Results of G4 and G4oe (README), paired with the existing runs. Gold / category read only here.

    python report.py

Vote "all-one" (../mmlu_bookrag_plus/compare_runs.py): answers of the finished samples + one vote from the
combined salvage call when any sample was cut; no vote -> "A". Paired bootstrap 95% CI and exact McNemar
(../mmlu_b1/compare.paired).

full (1,977 MMLU-Pro + 13 official samples; also reported on dev 500 / test 1,477 of
../mmlu_improved/splits/split.csv). G, G-min, Goe, E: ../mmlu_full_eval/logs/full (samples 1-3);
G4, G4oe: logs/full/g4.jsonl (the same samples 1-3 + sample 4).
dev (500, earlier dev samples): G, G-rerun, Goe = ../mmlu_rag2 g_re-low_vote_t10_dev (12/05 samples 1-3);
G4 = ../mmlu_baselines g4_low_t10_dev (the same + sample 4); G4oe = logs/dev/g4.jsonl (hard link of it).
Writes results/full/<system>_mmlu1977.csv, <system>_samples13.csv (G4, G4oe) and per_question.csv.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "mmlu_bookrag_plus"))
sys.path.insert(0, os.path.join(BASE, "mmlu_b1"))
from compare_runs import all_one   # noqa: E402
from compare import paired         # noqa: E402

FE = os.path.join(BASE, "mmlu_full_eval", "logs", "full")
RAG2 = os.path.join(BASE, "mmlu_rag2", "logs", "g_re-low_vote_t10_dev")
G4DEV = os.path.join(BASE, "mmlu_baselines", "logs", "g4_low_t10_dev")
FULL = [("G", f"{FE}/g.jsonl", f"{FE}/g.salvage_all.jsonl"),
        ("G-min", f"{FE}/g.jsonl", f"{FE}/g.salvage_all_eff-minimal.jsonl"),
        ("Goe", f"{FE}/g.jsonl", f"{FE}/g.salvage_all_ev.jsonl"),
        ("E", f"{FE}/e_g.jsonl", f"{FE}/e_g.salvage_all_ev.jsonl"),
        ("G4", f"{HERE}/logs/full/g4.jsonl", f"{HERE}/logs/full/g4.salvage_all.jsonl"),
        ("G4oe", f"{HERE}/logs/full/g4.jsonl", f"{HERE}/logs/full/g4.salvage_all_ev.jsonl")]
DEV = [("G", f"{RAG2}.jsonl", f"{RAG2}.salvage_all.jsonl"),
       ("G-rerun", f"{RAG2}.jsonl", f"{RAG2}.salvage_all_rerun.jsonl"),
       ("Goe", f"{RAG2}.jsonl", f"{RAG2}.salvage_all_ev.jsonl"),
       ("G4", f"{G4DEV}.jsonl", f"{G4DEV}.salvage_all.jsonl"),
       ("G4oe", f"{HERE}/logs/dev/g4.jsonl", f"{HERE}/logs/dev/g4.salvage_all_ev.jsonl")]
FULL_PAIRS = [("G4", "G4oe"), ("Goe", "G4oe"), ("G", "G4oe"), ("G", "G4"), ("E", "G4oe"), ("G-min", "G4oe"),
              ("B0", "G4oe"), ("B0-rerun", "G4oe"), ("B1-TW", "G4oe"), ("B0", "G4")]
DEV_PAIRS = [("G4", "G4oe"), ("Goe", "G4oe"), ("G", "G4oe"), ("G-rerun", "G4oe"), ("G", "G4")]
PROJECT = os.path.dirname(os.path.dirname(BASE))
OLD = {"B0": os.path.join(PROJECT, "RAG_yeeun/base_taein/openstax_BookRAG/logs/resp_mmlu_pro_full_llm.jsonl"),
       "B0-rerun": os.path.join(PROJECT, "RAG_yeeun/base_taein/openstax_BookRAG/logs/resp_mmlu_pro_full_llm_rerun1.jsonl"),
       "B1-TW": os.path.join(BASE, "mmlu_b1/logs/b1_tw.jsonl")}


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def system(name, log, salv, qids, gold):
    """letters, correctness and a stats line; None if a file is missing."""
    if not (os.path.exists(log) and os.path.exists(salv)):
        print(f"{name}: skipped (missing {log if not os.path.exists(log) else salv})")
        return None
    recs = {r["question_id"]: r for r in jl(log)}
    rows = jl(salv)
    comb = {r["question_id"]: r["letter"] for r in rows if "error" not in r}
    qs = [q for q in qids if q in recs]
    need = [q for q in qs if any(s["finish_reason"] == "length" for s in recs[q]["samples"])]
    let, calls, novote = {}, [], 0
    for q in qs:
        r = recs[q]
        keep = [s["letter"] for s in r["samples"] if s["finish_reason"] != "length"]
        keep += [comb[q]] if q in comb and len(keep) < len(r["samples"]) else []
        novote += not any(x is not None for x in keep)
        let[q], c = all_one(r, comb)
        calls.append(c)
    samples = [s for q in qs for s in recs[q]["samples"]]
    n = len(recs[qs[0]]["samples"])
    print(f"   {name}: questions {len(qs)}/{len(qids)}, reasoning errors {sum('error' in recs[q] for q in qs)}, "
          f"truncated {sum(s['finish_reason'] == 'length' for s in samples)}/{len(samples)}, all-{n}-cut "
          f"{sum(all(s['finish_reason'] == 'length' for s in recs[q]['samples']) for q in qs)}; salvage needed "
          f"{len(need)}, answered {sum(q in comb for q in need)}, error rows {sum('error' in r for r in rows)}, "
          f"unparsed {sum(comb.get(q, 0) is None for q in need)}, cut "
          f"{sum(r.get('finish_reason') == 'length' for r in rows if 'error' not in r)}; no vote -> 'A' {novote}; "
          f"calls mean {sum(calls) / len(calls):.2f} max {max(calls)}")
    return let, {q: f"({let[q]})" == gold[q] for q in let}


def pairs(right, plist, qs, label):
    print(f"-- {label} (a -> b: b minus a, paired bootstrap 95% CI, exact McNemar)")
    for a, b in plist:
        if a not in right or b not in right or not all(q in right[a] and q in right[b] for q in qs):
            continue
        r = paired([right[a][q] for q in qs], [right[b][q] for q in qs])
        print(f"  {a} -> {b}: {100 * r['acc_a']:.1f} -> {100 * r['acc_b']:.1f}  {100 * r['diff']:+.1f}%p "
              f"[{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}]  +{r['only_b']}/-{r['only_a']}  p={r['p']:.3f}  (n={len(qs)})")


def main():
    df = pd.read_csv(os.path.join(BASE, "mmlu_full_eval", "data", "full_ts13.csv"), dtype=str)
    gold = dict(zip(df["question_id"], df["answers"]))
    cat = dict(zip(df["question_id"], df["category"]))
    split = pd.read_csv(os.path.join(BASE, "mmlu_improved/splits/split.csv"), dtype=str)
    part = dict(zip(split["question_id"], split["split"]))
    sub = {"all1977": [q for q in df["question_id"] if cat[q] != "sample"]}
    sub["dev500"] = [q for q in sub["all1977"] if part.get(q) == "dev"]
    sub["test1477"] = [q for q in sub["all1977"] if part.get(q) == "test"]
    sub["samples13"] = [q for q in df["question_id"] if cat[q] == "sample"]
    cats = sorted({cat[q] for q in sub["all1977"]})

    print("== full run (samples 1-3 of ../mmlu_full_eval; no front call counted)")
    right, letters = {}, {}
    for name, log, salv in FULL:
        out = system(name, log, salv, list(df["question_id"]), gold)
        if out:
            letters[name], right[name] = out
    print("\n   accuracy: " + "  ".join(k for k in sub) + "  | " + " / ".join(cats) + " (1,977)")
    for n, x in right.items():
        print(f"   {n:6s} " + "  ".join(f"{100 * sum(x[q] for q in v) / len(v):.1f}" for v in sub.values())
              + "  | " + " / ".join(f"{100 * sum(x[q] for q in sub['all1977'] if cat[q] == c) / sum(cat[q] == c for q in sub['all1977']):.1f}"
                                    for c in cats))
    for n, path in OLD.items():
        recs = {r["question_id"]: r for r in jl(path)}
        right[n] = {q: f"({recs[q]['letter']})" == gold[q] for q in sub["all1977"]}
        print(f"   {n:6s} {100 * sum(right[n].values()) / len(right[n]):.1f} (1,977)  test1477 "
              f"{100 * sum(right[n][q] for q in sub['test1477']) / len(sub['test1477']):.1f}")
    for k in ("all1977", "test1477", "dev500"):
        pairs(right, FULL_PAIRS, sub[k], k)

    os.makedirs(os.path.join(HERE, "results", "full"), exist_ok=True)
    for n in ("G4", "G4oe"):
        if n in letters:
            for s, fname in (("all1977", f"{n}_mmlu1977.csv"), ("samples13", f"{n}_samples13.csv")):
                pd.DataFrame({"question_id": sub[s], "responses": [f"[ANSWER]: ({letters[n][q]})" for q in sub[s]]}
                             ).to_csv(os.path.join(HERE, "results", "full", fname), index=False, encoding="utf-8")
    rows = [{"question_id": q, "category": cat[q], "split": part.get(q, "sample"), "gold": gold[q],
             **{f"{n}_{k}": v[q] for n in letters for k, v in (("letter", letters[n]), ("correct", right[n]))}}
            for q in df["question_id"]]
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "full", "per_question.csv"), index=False, encoding="utf-8")

    print("\n== dev 500, earlier dev samples (12/05 G samples 1-3; G4/G4oe sample 4 from ../mmlu_baselines)")
    dright = {}
    for name, log, salv in DEV:
        out = system(name, log, salv, sub["dev500"], gold)
        if out:
            dright[name] = out[1]
    print("   accuracy: " + "  ".join(f"{n} {100 * sum(x.values()) / len(x):.1f}" for n, x in dright.items()))
    pairs(dright, DEV_PAIRS, sub["dev500"], "dev500 earlier samples")


if __name__ == "__main__":
    main()
