"""Accuracy of verifier runs under the combination rules R1–R3 (README 3.2), paired with the reference runs.

    python verify_report.py V1=logs/ver_p1_ev_dev.jsonl V0=logs/ver_p1_noev_dev.jsonl [--log G_LOG]

References (same 3 reasoning samples, G all-one with a combined salvage call): G, G rerun, G minimal
salvage, B1 per-option salvage (76.6%) and, if present, experiment E (BookRAG per-option salvage).
R1 verifier final; R2 verifier = one vote with the finished samples; R3 verifier final only when the
finished samples are not 3/3 unanimous. Unparsed / cut-off verifier output -> vote of the finished samples.
Calls are agent calls (the front call adds 1). gold and category are read only here.
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_bookrag_plus"))
from compare_runs import all_one, load, mcnemar_p  # noqa: E402  (not modified)
from run_vote import vote                         # noqa: E402

R2LOGS = os.path.join(os.path.dirname(HERE), "mmlu_rag2", "logs")
G_LOG = os.path.join(R2LOGS, "g_re-low_vote_t10_dev.jsonl")
REFS = {"G": "salvage_all", "G rerun": "salvage_all_rerun", "G minimal": "salvage_all_eff-minimal",
        "B1 opt-ev": "salvage_all_ev"}
E_SALV = os.path.join(HERE, "logs", "optbr_g_dev.salvage_all_ev.jsonl")


def salv_map(path):
    return {r["question_id"]: r.get("letter") for r in map(json.loads, open(path, encoding="utf-8"))}


def main():
    specs = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    recs = load(G_LOG)
    gold = {q: r["gold"].strip("()") for q, r in recs.items()}
    cat = {q: r["category"] for q, r in recs.items()}
    finals = {}
    for name, suf in REFS.items():
        comb = salv_map(os.path.join(R2LOGS, f"g_re-low_vote_t10_dev.{suf}.jsonl"))
        finals[name] = ({q: all_one(r, comb)[0] for q, r in recs.items()},
                        sum(all_one(r, comb)[1] for r in recs.values()) / len(recs))
    if os.path.exists(E_SALV):
        comb = salv_map(E_SALV)
        if len(comb) == 296:
            finals["E bookrag opt-ev"] = ({q: all_one(r, comb)[0] for q, r in recs.items()},
                                          sum(all_one(r, comb)[1] for r in recs.values()) / len(recs))
    refs = list(finals)
    print(f"{len(recs)} questions")
    for name, path in (s.split("=", 1) for s in specs):
        rows = {}
        for r in map(json.loads, open(path, encoding="utf-8")):
            if "error" not in r:
                rows[r["question_id"]] = r
        missing = [q for q in recs if q not in rows]
        n_cut = sum(r.get("finish_reason") == "length" for r in rows.values())
        n_unp = sum(r.get("letter") is None and r.get("finish_reason") != "length" for r in rows.values())
        changed = sum(bool(r.get("letter") and r["majority"] and r["letter"] != r["majority"]) for r in rows.values())
        print(f"\n{name}: {path}\n  rows {len(rows)}, missing/error {len(missing)}, verifier cut off {n_cut}, "
              f"unparsed {n_unp} ({100 * (n_cut + n_unp) / max(1, len(rows)):.1f}%), changed majority {changed}")
        if missing:
            continue
        r1, r2, r3, c3 = {}, {}, {}, 0
        for q, rec in recs.items():
            fin = [s["letter"] for s in rec["samples"] if s["finish_reason"] != "length"]
            v = rows[q].get("letter")
            base = vote(fin) or "A"
            r1[q] = v or base
            r2[q] = vote(fin + [v]) or "A"
            unanimous = len(fin) == 3 and len(set(fin)) == 1 and fin[0] is not None
            r3[q] = base if unanimous else (v or base)
            c3 += 3 if unanimous else 4
        finals[f"{name} R1"] = (r1, 4.0)
        finals[f"{name} R2"] = (r2, 4.0)
        finals[f"{name} R3"] = (r3, c3 / len(recs))
    print(f"\n{'run':22s} {'acc':>6s} {'calls':>6s}  " + " ".join(f"{c[:4]:>5s}" for c in sorted(set(cat.values())))
          + "   vs " + " | ".join(refs))
    for name, (fin, calls) in finals.items():
        right = {q: fin[q] == gold[q] for q in recs}
        bycat = Counter(cat[q] for q in recs if right[q])
        ncat = Counter(cat.values())
        cmp = []
        for ref in refs:
            if ref == name:
                cmp.append("–")
                continue
            rr = {q: finals[ref][0][q] == gold[q] for q in recs}
            w = sum(right[q] and not rr[q] for q in recs)
            l = sum(rr[q] and not right[q] for q in recs)
            cmp.append(f"+{w}/-{l} p={mcnemar_p(w, l):.3f}")
        print(f"{name:22s} {100 * sum(right.values()) / len(recs):5.1f}% {calls:6.2f}  "
              + " ".join(f"{100 * bycat[c] / ncat[c]:5.1f}" for c in sorted(ncat)) + "   " + " | ".join(cmp))


if __name__ == "__main__":
    main()
