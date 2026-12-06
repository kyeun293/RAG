"""Make a run_gen.py-style log with the first --n samples of each question, optionally replacing some
questions by the records of another log (for CRAG: questions with context from the CRAG run, the rest
from the run without retrieval, whose messages are the same B0 prompt the system would send).

    python make_log.py --base ../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl --n 2 --output logs/g2_dev.jsonl
    python make_log.py --base ../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl --n 2 \
        --override logs/crag_strips_re-low_n2_dev.jsonl --output logs/crag_strips_g2_dev.jsonl

The output is then salvaged with ../mmlu_rag2/salvage.py --combined (it rebuilds the messages from
`retrieved`, so questions without it get the B0 prompt). gold / category are copied for analysis only.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_improved"))
from run_vote import vote   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--override", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    base = [json.loads(line) for line in open(args.base, encoding="utf-8")]
    over = {}
    if args.override:
        over = {r["question_id"]: r for r in map(json.loads, open(args.override, encoding="utf-8"))}
        assert set(over) <= {r["question_id"] for r in base}
    n_over = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for r in base:
            src = over.get(r["question_id"], r)
            n_over += r["question_id"] in over
            assert "error" not in src and len(src["samples"]) >= args.n, src["question_id"]
            rec = dict(src, samples=src["samples"][:args.n], llm_calls=args.n, source=(
                os.path.basename(args.override) if r["question_id"] in over else os.path.basename(args.base)))
            rec["letter"] = vote([s["letter"] for s in rec["samples"]]) or "A"
            rec["gold"], rec["category"] = r["gold"], r["category"]
            rec["correct"] = f"({rec['letter']})" == rec["gold"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(base)} questions, {n_over} from {args.override}, first {args.n} samples -> {args.output}")


if __name__ == "__main__":
    main()
