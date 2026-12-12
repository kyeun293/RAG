"""Fill the B1 per-option passage cache that ../mmlu_rag2/salvage.py --option-evidence reads (Goe).

    python b1_option_hits.py INPUT.csv OUTPUT.option_hits.jsonl

Same function as the salvage step itself (../mmlu_rag2/option_compare.option_hits: query = stem + one
option, top 2 per option from textbooks + wiki, one batched embedding request per question), run for
every question in advance so that it can overlap the reasoning run (embeddings only, no chat call).
Resumable: questions already in OUTPUT are skipped.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from with_input import install  # noqa: E402


def main():
    input_csv, out = sys.argv[1], sys.argv[2]
    install(input_csv)
    from option_compare import option_hits
    df = pd.read_csv(input_csv, dtype=str, encoding="utf-8")
    prompts = dict(zip(df["question_id"], df["prompts"]))
    hits = option_hits(list(df["question_id"]), prompts, 2, out)
    missing = [q for q in df["question_id"] if q not in hits]
    print(f"done: {len(hits)} questions in cache, missing {len(missing)}", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
