"""Build the 4-sample reasoning log for G4 (no API calls).

    python merge_g4.py

Samples 1-3: mmlu_rag2 logs/g_re-low_vote_t10_dev.jsonl (12/05, low, T=1.0, the G reasoning).
Sample 4:    logs/g4_extra1_low_t10_dev.jsonl (run_gen.py --n 1, same prompt and settings).
Output:      logs/g4_low_t10_dev.jsonl in the run_gen.py record format, so that
             mmlu_rag2 salvage.py --combined can read it (one call with all truncated reasonings).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from sc_domain import vote          # noqa: E402  (same rule as run_vote.vote)

OLD = os.path.join(BASE, "mmlu_rag2", "logs", "g_re-low_vote_t10_dev.jsonl")
NEW = os.path.join(HERE, "logs", "g4_extra1_low_t10_dev.jsonl")
OUT = os.path.join(HERE, "logs", "g4_low_t10_dev.jsonl")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    old, new = load(OLD), {r["question_id"]: r for r in load(NEW)}
    assert len(old) == 500 and len(new) == 500, (len(old), len(new))
    bad = [r["question_id"] for r in old + list(new.values()) if "error" in r]
    assert not bad, f"records with error: {bad[:5]} (re-run step 1 with --resume)"
    with open(OUT, "w", encoding="utf-8") as f:
        for rec in old:
            add = new[rec["question_id"]]
            assert len(rec["samples"]) == 3 and len(add["samples"]) == 1
            assert add["valid_letters"] == rec["valid_letters"]
            out = dict(rec)
            out["samples"] = rec["samples"] + add["samples"]
            out["llm_calls"] = len(out["samples"])
            out["parse_failures"] = sum(s["letter"] is None for s in out["samples"])
            out["letter"] = vote([s["letter"] for s in out["samples"]]) or "A"
            out["merged_from"] = [os.path.relpath(OLD, BASE), os.path.relpath(NEW, BASE)]
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    cut = sum(s["finish_reason"] == "length" for r in load(OUT) for s in r["samples"])
    print(f"Saved {OUT}: 500 questions x 4 samples, truncated {cut}/2000")


if __name__ == "__main__":
    main()
