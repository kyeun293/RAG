"""Completeness checks used by run_full.sh between stages (no API call). Prints a count; exit 0 = complete.

    python check.py records LOG QIDS        # every qid has a record without "error" (front, reasoning, retrieval)
    python check.py hits FILE QIDS          # per-option hit cache covers every qid
    python check.py salvage LOG SALVAGE     # every question with a cut-off sample has a salvage answer row
"""
import json
import sys


def jl(path):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def main():
    kind, path = sys.argv[1], sys.argv[2]
    if kind in ("records", "hits"):
        qids = [q.strip() for q in open(sys.argv[3], encoding="utf-8") if q.strip()]
        ok = {r["question_id"] for r in jl(path) if "error" not in r}
        bad = [q for q in qids if q not in ok]
    else:
        need = [r["question_id"] for r in jl(path) if any(s["finish_reason"] == "length" for s in r["samples"])]
        ok = {r["question_id"] for r in jl(sys.argv[3]) if "error" not in r}
        bad = [q for q in need if q not in ok]
    print(f"{kind} {path}: missing {len(bad)}" + (f" e.g. {bad[:5]}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
