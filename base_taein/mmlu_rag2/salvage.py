"""Answer from truncated reasoning: one reasoning_effort "none" call per truncated sample.

Usage (from base_taein/mmlu_rag2/):
    python salvage.py --log logs/g_re-medium_vote_t10_dev.jsonl --temperature 1.0

For every sample of --log with finish_reason "length" (cut at max_tokens 4096, no answer),
the same system/user messages as the original call (B0, or B1 when the record has
"retrieved") are sent again with the cut reasoning appended and a request for the final
answer. Each such call is one more LLM invocation for that question; how many are allowed
within the 5-call limit is decided when the votes are combined (analyze.py), not here.

Output: logs/<log name>.salvage.jsonl, one line per salvaged sample
{question_id, sample, raw, letter, finish_reason, usage, api_attempts}. --resume skips done ones.
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from run_gen import chat, make_messages
from utils import extract_letter

SALVAGE_PROMPT = ("Your earlier reasoning on this question was cut off before you gave an answer:\n"
                  "<reasoning>\n{reasoning}\n</reasoning>\n\n"
                  "Based on this reasoning, choose the single best option and finish with exactly "
                  "one final line: [ANSWER]: (X)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out = os.path.splitext(args.log)[0] + ".salvage.jsonl"
    done = set()
    if args.resume and os.path.exists(out):
        for line in open(out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add((r["question_id"], r["sample"]))
    jobs = []
    for line in open(args.log, encoding="utf-8"):
        rec = json.loads(line)
        for i, s in enumerate(rec["samples"]):
            if s["finish_reason"] == "length" and (rec["question_id"], i) not in done:
                jobs.append((rec, i))
    print(f"{len(jobs)} truncated samples to salvage ({len(done)} already done)")

    lock = threading.Lock()
    f = open(out, "a" if args.resume else "w", encoding="utf-8")

    def work(job):
        rec, i = job
        question = rec_question[rec["question_id"]]
        letters = rec["valid_letters"]
        messages = make_messages(question, letters, rec.get("retrieved"), rec.get("short", False))
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\n" +
                        SALVAGE_PROMPT.format(reasoning=rec["samples"][i]["reasoning"] or "")}
        row = {"question_id": rec["question_id"], "sample": i}
        try:
            raw, _, finish, usage, attempts = chat(messages, args.temperature, "none")
            row.update(raw=raw, letter=extract_letter(raw, letters), finish_reason=finish,
                       usage=usage, api_attempts=attempts)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        with lock:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{row['question_id']}#{i}: {row.get('letter')}{' ERROR' if 'error' in row else ''}", flush=True)

    import pandas as pd
    from run_gen import config
    df = pd.read_csv(os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"), dtype={"question_id": str})
    rec_question = dict(zip(df["question_id"], df["prompts"].astype(str)))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, jobs))
    f.close()
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
