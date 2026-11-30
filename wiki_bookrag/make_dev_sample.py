"""Stratified dev sample for quick experiments (each run on all 1,977 questions takes a long time).

    py make_dev_sample.py --input mmlu_pro_subset.csv --output dev300.csv --per-category 60
Use the same file for every variant you compare, e.g.
    py run.py --mode llm_only --reasoning medium --input dev300.csv --output b_med.csv --log logs/b_med.jsonl
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", default="dev300.csv")
ap.add_argument("--per-category", type=int, default=60)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
df = pd.read_csv(a.input, encoding="utf-8")
col = "category" if "category" in df.columns else None
if col:
    out = pd.concat([g.sample(min(len(g), a.per_category), random_state=a.seed) for _, g in df.groupby(col)])
else:
    out = df.sample(min(len(df), a.per_category * 5), random_state=a.seed)
out.sort_index().to_csv(a.output, index=False, encoding="utf-8")
print(f"{len(out)} questions -> {a.output}")
