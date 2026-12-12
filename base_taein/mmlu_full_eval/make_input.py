"""Input CSV for the full evaluation: the 1,977 MMLU-Pro questions + the 13 MMLU questions of the
official test_samples.csv (rows 13-25; rows 1-12 are Ewha questions, out of scope here).

    python make_input.py                      # -> data/full_ts13.csv (1,990 rows)
    python make_input.py --smoke 7            # -> data/smoke.csv (13 samples + 7 subset questions)

Columns question_id, category, prompts, answers. Sample rows get question_id row-NNNN (their 1-based row
in test_samples.csv, as run.py would name them) and category "sample". answers / category are used only
for evaluation after answering (report.py), never by the systems.
Also writes data/<name>_qids.txt (all question ids, one per line).
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SUBSET = os.path.join(BASE, "data", "mmlu_pro_subset.csv")
SAMPLES = os.path.join(os.path.dirname(os.path.dirname(BASE)), "course", "test_samples.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="small check input: samples + N subset questions")
    args = ap.parse_args()

    sub = pd.read_csv(SUBSET, dtype=str, encoding="utf-8")[["question_id", "category", "prompts", "answers"]]
    ts = pd.read_csv(SAMPLES, dtype=str, encoding="utf-8")
    ts["question_id"] = [f"row-{i:04d}" for i in range(1, len(ts) + 1)]
    ts = ts.iloc[12:].copy()                      # rows 13-25: MMLU-Pro
    assert len(ts) == 13 and ts["prompts"].iloc[0].startswith("QUESTION13)")
    ts["category"] = "sample"
    ts["answers"] = ts["answers"].str.strip()
    assert ts["answers"].str.fullmatch(r"\([A-J]\)").all()
    if args.smoke:
        # law and philosophy first: they are the most often cut off, so salvage gets exercised
        pick = pd.concat([sub[sub["category"] == c].head(2) for c in ["law", "philosophy", "history"]]
                         + [sub[sub["category"] == c].head(1) for c in ["business", "psychology"]]).head(args.smoke)
        df, name = pd.concat([pick, ts[sub.columns]]), "smoke"
    else:
        df, name = pd.concat([sub, ts[sub.columns]]), "full_ts13"
    assert df["question_id"].is_unique
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    df.to_csv(os.path.join(HERE, "data", f"{name}.csv"), index=False, encoding="utf-8")
    with open(os.path.join(HERE, "data", f"{name}_qids.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(df["question_id"]) + "\n")
    print(f"{name}: {len(df)} rows ({(df['category'] == 'sample').sum()} samples)")


if __name__ == "__main__":
    main()
