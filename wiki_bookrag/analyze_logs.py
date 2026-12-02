"""Why is RAG not better than closed-book?  Paired analysis of two run logs.

    py run.py --mode llm_only --input data/test_samples.csv --output base.csv --log logs/base.jsonl
    py run.py --input data/test_samples.csv --output rag.csv --log logs/rag.jsonl --index-root index/full
    py analyze_logs.py --input data/test_samples.csv --base logs/base.jsonl --rag logs/rag.jsonl

Prints: accuracy of both runs (+ 95% interval), how many questions RAG fixed / broke (exact McNemar test),
per-source and per-domain breakdowns, accuracy vs. retrieval confidence, an offline simulation of the
"use RAG only when retrieval is confident" gate (no API calls), and the retrieved articles of the
questions RAG broke so you can see whether retrieval or the model's use of it is at fault.
"""
import argparse
import json
import math
import re
import sys

import numpy as np
import pandas as pd


def load_log(path):
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[str(r["question_id"])] = r
    return recs


def mcnemar_p(b, c):
    """Exact two-sided p for discordant pairs b (RAG-only right) vs c (base-only right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def best_text(rec):
    tr = rec.get("trace") or {}
    if "best_text" in tr:
        return tr["best_text"]
    nodes = tr.get("nodes") or []
    return max((n["text"] for n in nodes), default=None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--base", required=True, help="log of the closed-book run (--mode llm_only)")
    ap.add_argument("--rag", required=True, help="log of the RAG run")
    ap.add_argument("--show", type=int, default=12, help="how many broken questions to print")
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8")
    ids = (df["question_id"].astype(str).tolist() if "question_id" in df.columns
           else [f"row-{i:04d}" for i in range(1, len(df) + 1)])
    gold = df["answers"].astype(str).str.strip().tolist()
    gcol = "category" if "category" in df.columns else ("source" if "source" in df.columns else None)
    base, rag = load_log(args.base), load_log(args.rag)
    rows = []
    for i, (qid, g) in enumerate(zip(ids, gold)):
        if qid in base and qid in rag:
            b, r = base[qid], rag[qid]
            rows.append(dict(i=i, qid=qid, gold=g, bl=b["letter"], rl=r["letter"],
                             bok=f"({b['letter']})" == g, rok=f"({r['letter']})" == g,
                             best=best_text(r), brec=b, rrec=r,
                             dom=((r.get("trace") or {}).get("plan", {}).get("domains") or ["-"])[0],
                             plen=len(str(df["prompts"].iloc[i])),
                             src=(str(df[gcol].iloc[i]).lower() if gcol else "all")))
    d = pd.DataFrame(rows)
    n = len(d)
    if not n:
        sys.exit("no common question_ids between the two logs")

    print(f"questions compared: {n}")
    for name, col, recs in (("closed-book", "bok", base), ("RAG", "rok", rag)):
        k = int(d[col].sum())
        lo, hi = wilson(k, n)
        fb = sum(1 for q in d.qid if recs[q].get("fallback"))
        er = sum(1 for q in d.qid if recs[q].get("error"))
        print(f"  {name:12s} {100 * k / n:5.1f}%  (95% CI {100 * lo:.1f}-{100 * hi:.1f})  fallback={fb} error={er}")
    gain = int((d.rok & ~d.bok).sum())
    loss = int((~d.rok & d.bok).sum())
    print(f"\nRAG fixed {gain} questions and broke {loss} (both right {int((d.rok & d.bok).sum())}, "
          f"both wrong {int((~d.rok & ~d.bok).sum())});  exact McNemar p = {mcnemar_p(gain, loss):.3f}")
    pv = mcnemar_p(gain, loss)
    print("  -> " + ("significant at 5%: the difference is unlikely to be noise" if pv < 0.05 else
                     "p > 0.05: within noise for this many questions"))
    print(f"  answer changed by RAG: {int((d.bl != d.rl).sum())}/{n}")

    def table(by, title):
        print(f"\n{title}")
        print(f"  {'':16s} {'n':>5s} {'closed':>7s} {'RAG':>6s} {'fixed':>6s} {'broke':>6s}")
        for key, g in d.groupby(by):
            print(f"  {str(key):16s} {len(g):5d} {100 * g.bok.mean():6.1f}% {100 * g.rok.mean():5.1f}% "
                  f"{int((g.rok & ~g.bok).sum()):6d} {int((~g.rok & g.bok).sum()):6d}")

    if gcol:
        table("src", f"by dataset column '{gcol}'")
    table("dom", "by predicted domain")
    if gcol:
        known = d[d.src.isin([x.lower() for x in ("Law", "Psychology", "Business", "Philosophy", "History")])]
        if len(known):
            acc = (known.src == known.dom.str.lower()).mean()
            print(f"\ndomain classification accuracy vs '{gcol}': {100 * acc:.1f}% ({len(known)} q)")
            print(pd.crosstab(known.src.rename(gcol), known.dom.str.lower().rename("pred")).to_string())

    has = d.best.notna()
    if has.any():
        print("\naccuracy vs. retrieval confidence (best passage text score, quartiles)")
        sub = d[has].copy()
        sub["q"] = pd.qcut(sub.best, 4, duplicates="drop")
        print(f"  {'score range':24s} {'n':>5s} {'closed':>7s} {'RAG':>6s}")
        for q, g in sub.groupby("q", observed=True):
            print(f"  {str(q):24s} {len(g):5d} {100 * g.bok.mean():6.1f}% {100 * g.rok.mean():5.1f}%")
        print("\noffline gate simulation: RAG answer if best score >= t, else closed-book answer")
        print(f"  {'t':>8s} {'RAG used':>9s} {'accuracy':>9s}")
        for t in [None] + sorted(set(np.round(sub.best.quantile([.1, .25, .5, .75]).values, 3))):
            use = has & (True if t is None else (d.best >= t))
            acc = np.where(use, d.rok, d.bok).mean()
            print(f"  {'always' if t is None else t:>8} {int(use.sum()):9d} {100 * acc:8.1f}%")
        print("  (choose t on a dev split, not on the questions you report)")

    cite = d.rrec.map(lambda r: bool(re.search(r"passage|\[\d\]|according to the (text|article)", r.get("raw", ""), re.I)))
    print("\ndoes the RAG answer's reasoning lean on a passage?  (same questions, closed-book vs RAG)")
    print(f"  {'cites passage':16s} {'n':>5s} {'closed':>7s} {'RAG':>6s}")
    for key, g in d.groupby(cite):
        print(f"  {str(key):16s} {len(g):5d} {100 * g.bok.mean():6.1f}% {100 * g.rok.mean():5.1f}%")
    print("  (RAG much lower than closed on the 'True' row = the model is being misled by passages)")

    if gcol and d.src.nunique() > 1:
        print("\nper-category policy (RAG only where it helped), validated on held-out halves")
        accs = []
        for f in (0, 1):
            dev, te = d[d.i % 2 != f], d[d.i % 2 == f]
            net = {c: int((g.rok & ~g.bok).sum()) - int((~g.rok & g.bok).sum()) for c, g in dev.groupby("src")}
            on = sorted(c for c, v in net.items() if v > 0)
            acc = np.where(te.src.isin(on), te.rok, te.bok).mean()
            accs.append((acc, te.bok.mean(), te.rok.mean()))
            print(f"  half {f}: RAG on for {on or 'nothing'}  ->  {100 * acc:.1f}%  "
                  f"(closed {100 * te.bok.mean():.1f}%, always-RAG {100 * te.rok.mean():.1f}%)")
        print(f"  mean: policy {100 * np.mean([a[0] for a in accs]):.1f}%  closed {100 * np.mean([a[1] for a in accs]):.1f}%"
              f"  always-RAG {100 * np.mean([a[2] for a in accs]):.1f}%   (categories chosen on the other half)")

    print("\nby prompt length (long passage / scenario questions are the usual RAG casualties)")
    d["lenbin"] = pd.cut(d.plen, [0, 500, 1000, 1500, 2500, 10 ** 6],
                         labels=["<=500", "501-1000", "1001-1500", "1501-2500", ">2500"])
    print(f"  {'chars':16s} {'n':>5s} {'closed':>7s} {'RAG':>6s} {'fixed':>6s} {'broke':>6s}")
    for key, g in d.groupby("lenbin", observed=True):
        print(f"  {str(key):16s} {len(g):5d} {100 * g.bok.mean():6.1f}% {100 * g.rok.mean():5.1f}% "
              f"{int((g.rok & ~g.bok).sum()):6d} {int((~g.rok & g.bok).sum()):6d}")
    print("offline gate simulation by length: RAG answer if prompt <= t chars, else closed-book answer")
    print(f"  {'t':>8s} {'RAG used':>9s} {'accuracy':>9s}")
    for t in (None, 500, 800, 1000, 1500, 2500):
        use = (d.plen <= t) if t else pd.Series(True, index=d.index)
        acc = np.where(use, d.rok, d.bok).mean()
        print(f"  {'always' if t is None else t:>8} {int(use.sum()):9d} {100 * acc:8.1f}%")
    print("  (run.py --max-rag-chars t applies the same rule for real, and also skips the classifier call)")

    broke = d[~d.rok & d.bok]
    if len(broke):
        print(f"\nquestions RAG broke (first {min(args.show, len(broke))}):  gold / closed-book / RAG  -> retrieved articles")
        for _, r in broke.head(args.show).iterrows():
            tr = r.rrec.get("trace") or {}
            arts = [f"{n.get('domain', '')}:{n.get('title', n['id'])}" for n in (tr.get("nodes") or [])]
            seen = list(dict.fromkeys(arts))[:6]
            print(f"  {r.qid}: {r.gold} / ({r.bl}) / ({r.rl})  domains={tr.get('plan', {}).get('domains')}  "
                  f"best={r.best}  {seen}")
        print("  -> if the articles are off-topic: retrieval problem; if they are on-topic but the answer still "
              "flipped: the model is misusing passages (try --answer-style verify, fewer passages, gating).")


if __name__ == "__main__":
    main()
