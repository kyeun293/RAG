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

--combined: one call per question instead, showing all of its truncated reasonings at once
(at most 1 extra call, so 3 + 1 = 4 calls and one call left for another step).
Output logs/<log name>.salvage_all.jsonl; "sample" is the list of truncated sample indexes.
--option-evidence (with --combined): the per-option passages of option_compare.py (top 2 per
option, textbooks + wiki, cached in logs/<log name>.option_hits.jsonl) are put before the
question, with the B1 passage sentence; output .salvage_all_ev.jsonl. --tag adds a suffix to
the output name (e.g. a repeated run without evidence, to measure run-to-run noise).
--hits-file F (with --combined): passages from a retrieve_variants.py file ({question_id, retrieved})
are put before the question in the B1 format ("Context: [1] ...") with the B1 passage sentence.
--effort sets reasoning_effort of the salvage call (default none); a cut-off salvage answer has no vote.
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from option_compare import EVIDENCE_SENTENCE, option_hits, split_options
from run_gen import chat, config, make_messages
from utils import extract_letter

SALVAGE_PROMPT = ("Your earlier reasoning on this question was cut off before you gave an answer:\n"
                  "<reasoning>\n{reasoning}\n</reasoning>\n\n"
                  "Based on this reasoning, choose the single best option and finish with exactly "
                  "one final line: [ANSWER]: (X)")
COMBINED_PROMPT = ("Your earlier reasoning attempts on this question were cut off before you gave an answer:\n"
                   "{attempts}\n\n"
                   "Based on these attempts, choose the single best option and finish with exactly "
                   "one final line: [ANSWER]: (X)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--option-evidence", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--hits-file", default=None)
    parser.add_argument("--effort", default="none", help="reasoning_effort of the salvage call")
    args = parser.parse_args()
    assert args.combined or not args.option_evidence

    out = os.path.splitext(args.log)[0] + (
        (".salvage_all" + ("_ev" if args.option_evidence else "")) if args.combined else ".salvage") + args.tag + ".jsonl"
    done = set()
    if args.resume and os.path.exists(out):
        for line in open(out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add((r["question_id"], r["sample"]) if not args.combined else r["question_id"])
    jobs = []
    for line in open(args.log, encoding="utf-8"):
        rec = json.loads(line)
        cut = [i for i, s in enumerate(rec["samples"]) if s["finish_reason"] == "length"]
        if args.combined:
            if cut and rec["question_id"] not in done:
                jobs.append((rec, cut))
        else:
            jobs.extend((rec, i) for i in cut if (rec["question_id"], i) not in done)
    print(f"{len(jobs)} {'questions' if args.combined else 'truncated samples'} to salvage ({len(done)} already done)")

    lock = threading.Lock()
    f = open(out, "a" if args.resume else "w", encoding="utf-8")

    def work(job):
        rec, i = job
        question = rec_question[rec["question_id"]]
        letters = rec["valid_letters"]
        messages = make_messages(question, letters, rec.get("retrieved"), rec.get("short", False))
        if args.combined:
            attempts = "\n".join(f"<attempt {k}>\n{rec['samples'][j]['reasoning'] or ''}\n</attempt {k}>"
                                 for k, j in enumerate(i, 1))
            extra = COMBINED_PROMPT.format(attempts=attempts)
            if args.hits_file:
                ctx = "\n\n".join(f"[{n}] {h['text']}" for n, h in enumerate(file_hits[rec["question_id"]], 1))
                messages[0] = {"role": "system", "content": messages[0]["content"] + "\n" + config.PASSAGE_SENTENCE}
                messages[-1] = {"role": "user", "content": f"Context:\n{ctx}\n\n" + messages[-1]["content"]}
            if args.option_evidence:
                _, opts = split_options(question)
                blocks = ["Passages for ({}) {}:\n{}".format(c, opts.get(c, ""), "\n".join(
                    f"[{c}{n}] {h['text']}" for n, h in enumerate(hits[rec["question_id"]][c], 1)))
                    for c in hits[rec["question_id"]]]
                messages[0] = {"role": "system", "content": messages[0]["content"] + "\n" + EVIDENCE_SENTENCE}
                messages[-1] = {"role": "user", "content": "\n\n".join(blocks) + "\n\n" + messages[-1]["content"]}
        else:
            extra = SALVAGE_PROMPT.format(reasoning=rec["samples"][i]["reasoning"] or "")
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\n" + extra}
        row = {"question_id": rec["question_id"], "sample": i}
        try:
            raw, _, finish, usage, attempts = chat(messages, args.temperature, args.effort)
            row.update(raw=raw, letter=extract_letter(raw, letters), finish_reason=finish,
                       usage=usage, api_attempts=attempts)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        with lock:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{row['question_id']}#{i}: {row.get('letter')}{' ERROR' if 'error' in row else ''}", flush=True)

    import pandas as pd
    df = pd.read_csv(os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"), dtype={"question_id": str})
    rec_question = dict(zip(df["question_id"], df["prompts"].astype(str)))
    file_hits = {}
    if args.hits_file:
        file_hits = {r["question_id"]: r["retrieved"] for r in map(json.loads, open(args.hits_file, encoding="utf-8"))}
        assert all(rec["question_id"] in file_hits for rec, _ in jobs), "--hits-file lacks questions"
    hits = {}
    if args.option_evidence:
        hits = option_hits([rec["question_id"] for rec, _ in jobs], rec_question, 2,
                           os.path.splitext(args.log)[0] + ".option_hits.jsonl")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, jobs))
    f.close()
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
