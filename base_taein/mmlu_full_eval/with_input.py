"""Run an existing experiment script unchanged on another input CSV.

    python with_input.py INPUT.csv SCRIPT.py [script args ...]

../mmlu_rag2/salvage.py and ../mmlu_bookrag_c4/option_retrieve.py read the question text only from
data/mmlu_pro_subset.csv. Here pandas.read_csv is redirected from that file to INPUT.csv (a superset
of its columns), so the 13 official sample questions can go through the same code.

Option splitting: ../mmlu_rag2/option_compare.split_options (used for the per-option passages of Goe
and E) needs every option at the start of a line. 3 of the 13 sample questions separate options with
U+2028 or put a space before "(X)", so they would get no per-option passages. The patched version
normalizes only those two things before calling the original; on the 1,977 subset questions it returns
exactly what the original returns (checked by `python with_input.py --check INPUT.csv`).
The prompts sent to the model are not changed.
"""
import os
import re
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SUBSET = os.path.realpath(os.path.join(BASE, "data", "mmlu_pro_subset.csv"))
_OPT_LINE = re.compile(r"^[ \t]+(?=\([A-J]\))")


def normalize_options(question):
    return "\n".join(_OPT_LINE.sub("", line) for line in question.replace(" ", "\n").split("\n"))


def install(input_csv):
    import pandas as pd
    input_csv = os.path.abspath(input_csv)
    real = pd.read_csv

    def read_csv(path, *args, **kwargs):
        if isinstance(path, str) and os.path.realpath(path) == SUBSET:
            path = input_csv
        return real(path, *args, **kwargs)

    pd.read_csv = read_csv
    sys.path.insert(0, os.path.join(BASE, "mmlu_rag2"))
    import option_compare
    original = option_compare.split_options
    option_compare.split_options = lambda q: original(normalize_options(q))
    option_compare.split_options_original = original


def check(input_csv):
    import pandas as pd
    install(input_csv)
    import option_compare
    from utils import option_letters
    df = pd.read_csv(input_csv, dtype=str)
    bad = 0
    for q, p, c in zip(df["question_id"], df["prompts"], df["category"]):
        new = option_compare.split_options(p)
        if c != "sample" and new != option_compare.split_options_original(p):
            print(f"{q}: normalized split differs from the original"); bad += 1
        if list(new[1]) != option_letters(p):
            print(f"{q}: options {list(new[1])} vs valid letters {option_letters(p)}"); bad += 1
    print(f"{len(df)} questions checked, problems {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(sys.argv[2])
    input_csv, script = sys.argv[1], os.path.abspath(sys.argv[2])
    install(input_csv)
    sys.argv = [script] + sys.argv[3:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")
