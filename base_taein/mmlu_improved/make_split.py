"""Fixed dev/test split of the 1,977 MMLU-Pro questions (stratified by category).

    python make_split.py            # writes splits/split.csv and splits/split_meta.json

dev (500) is used for every setting decision (temperature, number of votes, context
mixing); test (1,477) is used once, for the final comparison. Per-category dev sizes
are proportional to the category sizes (largest-remainder rounding), and questions
inside each category are drawn with a fixed seed. Only question_id and category are
read for the split; prompts and answers are not used.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv")


def dev_counts(sizes, n_dev):
    """Largest-remainder allocation of n_dev over categories, proportional to sizes."""
    total = sum(sizes.values())
    exact = {c: n_dev * s / total for c, s in sizes.items()}
    counts = {c: int(np.floor(v)) for c, v in exact.items()}
    left = n_dev - sum(counts.values())
    for c in sorted(exact, key=lambda c: (-(exact[c] - counts[c]), c))[:left]:
        counts[c] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--n-dev", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "splits"))
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8", usecols=["question_id", "category"])
    df["question_id"] = df["question_id"].astype(str)
    assert df["question_id"].is_unique, "question_id must be unique"
    sizes = df["category"].value_counts().to_dict()
    counts = dev_counts(sizes, args.n_dev)

    rng = np.random.default_rng(args.seed)
    dev = set()
    for cat in sorted(sizes):                       # fixed category order for the rng
        ids = sorted(df.loc[df["category"] == cat, "question_id"])
        dev.update(rng.choice(ids, size=counts[cat], replace=False).tolist())

    df["split"] = np.where(df["question_id"].isin(dev), "dev", "test")
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, "split.csv")
    df[["question_id", "category", "split"]].to_csv(out, index=False, encoding="utf-8")

    table = df.groupby(["category", "split"]).size().unstack(fill_value=0)
    meta = {"input": os.path.relpath(args.input, HERE),
            "input_sha256": hashlib.sha256(open(args.input, "rb").read()).hexdigest(),
            "seed": args.seed, "n_dev": int((df["split"] == "dev").sum()),
            "n_test": int((df["split"] == "test").sum()),
            "per_category": {c: {"dev": int(r["dev"]), "test": int(r["test"])}
                             for c, r in table.iterrows()},
            "split_sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}
    with open(os.path.join(args.out_dir, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(table.assign(total=table.sum(axis=1)).to_string())
    print(f"dev {meta['n_dev']}, test {meta['n_test']} -> {out}")


if __name__ == "__main__":
    main()
