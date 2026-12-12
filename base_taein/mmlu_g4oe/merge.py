"""Append a 4th reasoning sample to an existing 3-sample log (no API calls).

    python merge.py BASE.jsonl EXTRA.jsonl OUT.jsonl

BASE:  3-sample run_gen.py log (e.g. ../mmlu_full_eval/logs/full/g.jsonl, shared by G, G-min, Goe, E).
EXTRA: 1-sample run_gen.py log of the same questions, same prompt and settings (--n 1).
OUT:   run_gen.py record format with samples = BASE samples + EXTRA sample, so that
       ../mmlu_rag2/salvage.py --combined reads it (one call with all cut-off reasonings).
"letter"/"correct" are the 4-sample vote without salvage (not a system output).
Same steps as ../mmlu_baselines/merge_g4.py, with the paths as arguments.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_improved"))
from run_vote import vote   # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    base_path, extra_path, out_path = sys.argv[1:4]
    base, extra = load(base_path), {r["question_id"]: r for r in load(extra_path)}
    assert len(extra) == len(base) and all(r["question_id"] in extra for r in base), (len(base), len(extra))
    bad = [r["question_id"] for r in base + list(extra.values()) if "error" in r]
    assert not bad, f"records with error: {bad[:5]} (re-run the extra sample with --resume)"
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in base:
            add = extra[rec["question_id"]]
            assert len(rec["samples"]) == 3 and len(add["samples"]) == 1
            assert add["valid_letters"] == rec["valid_letters"]
            out = dict(rec)
            out["samples"] = rec["samples"] + add["samples"]
            out["llm_calls"] = len(out["samples"])
            out["parse_failures"] = sum(s["letter"] is None for s in out["samples"])
            out["letter"] = vote([s["letter"] for s in out["samples"]]) or "A"
            if "gold" in out:
                out["correct"] = f"({out['letter']})" == out["gold"]
            out["merged_from"] = [os.path.relpath(base_path, HERE), os.path.relpath(extra_path, HERE)]
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    recs = load(out_path)
    cut = sum(s["finish_reason"] == "length" for r in recs for s in r["samples"])
    print(f"Saved {out_path}: {len(recs)} questions x 4 samples, truncated {cut}/{4 * len(recs)}")


if __name__ == "__main__":
    main()
