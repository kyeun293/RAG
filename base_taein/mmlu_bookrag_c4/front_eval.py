"""Offline check of a front-call log against criteria C1, C2, C3a (README 1.2). No API call.

    python front_eval.py logs/front_v1_dev.jsonl [more logs ...]

Uses the gold `category` (evaluation only) and the MMLU-Pro source subject
(../mmlu_rag2/results/mmlu_pro_src.csv, analysis only) to list misses.
"""
import json
import os
import re
import sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
# option labels as written in the prompts ("(B)"), "option B", "answer is"; statute parts like "404(a)" are fine
LEAK = re.compile(r"\([A-J]\)|\b[Oo]ption [A-J]\b|\b[Aa]nswer is\b")


def check(path, cat, src):
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    n = len(recs)
    errors = sum("error" in r for r in recs)
    plans = [(r["question_id"], r["plan"]) for r in recs if "error" not in r]
    unusable = sum(p["domain"] is None or not p["parsed"] for _, p in plans)
    calls = Counter(r["llm_calls"] for r in recs)
    ok, tot = Counter(), Counter()
    miss = Counter()
    for q, p in plans:
        g = cat[q]
        tot[g] += 1
        ok[g] += p["domain"] == g
        if p["domain"] != g:
            miss[(src[q], p["domain"])] += 1
    acc = sum(ok.values()) / n
    per = {g: ok[g] / tot[g] for g in sorted(tot)}
    no_query = sum(not p["queries"] for _, p in plans if p["parsed"])
    leaks = [(q, s) for q, p in plans for s in p["queries"] if LEAK.search(s)]
    c1 = set(calls) == {1} and errors == 0 and unusable <= 0.01 * n
    c2 = acc >= 0.90 and min(per.values()) >= 0.80
    c3a = no_query == 0 and not leaks
    print(f"== {path}  (n={n})")
    print(f"C1 {'PASS' if c1 else 'FAIL'}: calls {dict(calls)}, errors {errors}, unusable {unusable}")
    print(f"C2 {'PASS' if c2 else 'FAIL'}: domain {acc:.1%}; " + ", ".join(f"{g} {v:.1%}" for g, v in per.items()))
    print(f"C3a {'PASS' if c3a else 'FAIL'}: plans without query {no_query}, leaking queries {len(leaks)}")
    for q, s in leaks[:5]:
        print(f"   leak {q}: {s}")
    print("misses (source -> predicted):", ", ".join(f"{s.replace('ori_mmlu-', '')}->{d} {k}"
                                                   for (s, d), k in miss.most_common()))


def main():
    df = pd.read_csv(os.path.join(BASE, "data", "mmlu_pro_subset.csv"), usecols=["question_id", "category"])
    cat = dict(zip(df.question_id, df.category))
    src = dict(pd.read_csv(os.path.join(BASE, "mmlu_rag2", "results", "mmlu_pro_src.csv")).values)
    for path in sys.argv[1:]:
        check(path, cat, src)


if __name__ == "__main__":
    main()
