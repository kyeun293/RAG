"""C2/C3: per-option retrieval + one re-decision call (the 5th call) on weak votes.

Usage (from base_taein/mmlu_rag2/):
    python option_compare.py --log logs/g_re-low_vote_t10_dev.jsonl --variant ev-none
    python option_compare.py --log logs/g_re-low_vote_t10_dev.jsonl --report

Base system G: the votes of --log (3 reasoning samples) plus the combined salvage answer
(salvage.py --combined) counted once when any sample was truncated: at most 4 calls.
A vote is strong when at least two untruncated samples agree; it is then final (no 5th call).
Otherwise (weak vote: most of these are questions whose 3 reasonings were all cut off):
- per-option retrieval: for every option, the query "stem + option text" retrieves the top
  --k passages from textbooks + wiki (B1 indexes; embeddings only, one batched request per
  question; cached in logs/<log>.option_hits.jsonl);
- one call re-decides, told which options the earlier attempts chose. Its answer is final
  when it parses to a valid letter; otherwise (cut off, unparsed, error) the vote stands.

Variants (same questions and prompt; ev-* include the per-option passages, noev-* do not,
which separates the retrieval effect from the effect of one more look):
    ev-none, noev-none (reasoning_effort none), ev-low, noev-low (low).
Output: logs/<log>.compare_<variant>.jsonl.
"""
import argparse
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import analyze as A
from run_gen import chat, config
from utils import extract_letter

VARIANTS = {"ev-none": (True, "none"), "noev-none": (False, "none"),
            "ev-low": (True, "low"), "noev-low": (False, "low")}
DECIDE_SYSTEM = """You are an expert answering a multiple-choice exam question.
Earlier attempts at this question were inconclusive. Re-examine the question and decide.
- For calculations, write out each step.
- Compare the options carefully and eliminate wrong ones.
Reason concisely, then finish with exactly one final line: [ANSWER]: (X)"""
EVIDENCE_SENTENCE = ("Passages retrieved for each option are given; they may be incomplete or only partly "
                     "relevant. Use them when they apply, otherwise rely on your own expert knowledge.")


def split_options(question):
    """(stem, {letter: option text}) from the 'QUESTIONn) ...\\n(A) ...' prompt."""
    stem, opts, cur = [], {}, None
    for line in question.split("\n"):
        if len(line) >= 3 and line[0] == "(" and line[2] == ")" and line[1].isupper():
            cur = line[1]
            opts[cur] = line[3:].strip()
        elif cur is None:
            stem.append(line)
        else:
            opts[cur] += " " + line.strip()
    return "\n".join(stem).strip(), opts


def base_votes(rec, comb):
    keep = [s["letter"] for s in rec["samples"] if s["finish_reason"] != "length"]
    if len(keep) < len(rec["samples"]) and rec["question_id"] in comb:
        keep.append(comb[rec["question_id"]])
    return keep


def strong(rec):
    full = Counter(s["letter"] for s in rec["samples"] if s["finish_reason"] != "length" and s["letter"])
    return bool(full) and max(full.values()) >= 2


def option_hits(qids, prompts, k, path):
    """{qid: {letter: [hits]}} with one batched embedding request per question."""
    hits = {}
    if os.path.exists(path):
        hits = {r["question_id"]: r["hits"] for r in map(json.loads, open(path, encoding="utf-8"))}
    todo = [q for q in qids if q not in hits]
    if not todo:
        return hits
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mmlu_b1"))
    from b1_retriever import B1Retriever
    from build_index import embed_batch, normalize
    retriever = B1Retriever(["textbooks", "wiki"])
    with open(path, "a", encoding="utf-8") as f:
        for n, q in enumerate(todo, 1):
            stem, opts = split_options(prompts[q])
            letters = list(opts)
            qv = normalize(embed_batch([f"{stem}\n{opts[c]}" for c in letters], config.EMBED_QUERY_MODEL))
            per = {c: [] for c in letters}
            for ix in retriever.indexes.values():
                scores = np.asarray(ix.vectors @ qv.T)          # (n_chunks, n_options), one pass
                for j, c in enumerate(letters):
                    col = scores[:, j]
                    top = np.argpartition(-col, k)[:k]
                    per[c] += [(float(col[i]), ix.kb, int(i)) for i in top]
            h = {}
            for c in letters:
                best = sorted(per[c], key=lambda t: -t[0])[:k]
                h[c] = [{"kb": kb, "chunk_id": i, "doc_id": retriever.indexes[kb].chunks[i][0],
                         "score": round(s, 4), "text": retriever.indexes[kb].chunks[i][2]} for s, kb, i in best]
            hits[q] = h
            f.write(json.dumps({"question_id": q, "hits": h}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"retrieved {n}/{len(todo)}", flush=True)
    return hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS))
    parser.add_argument("--k", type=int, default=2, help="passages per option")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    stem_path = os.path.splitext(args.log)[0]
    recs = A.load(args.log)
    comb = {r["question_id"]: r["letter"] for r in map(json.loads, open(stem_path + ".salvage_all.jsonl", encoding="utf-8"))
            if "error" not in r}
    votes = {q: base_votes(r, comb) for q, r in recs.items()}
    weak = [q for q, r in recs.items() if not strong(r)]
    if args.report:
        report(recs, votes, weak, stem_path)
        return
    assert args.variant, "--variant or --report"

    df = pd.read_csv(os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"), dtype={"question_id": str})
    prompts = dict(zip(df["question_id"], df["prompts"].astype(str)))
    use_ev, effort = VARIANTS[args.variant]
    hits = option_hits(weak, prompts, args.k, stem_path + ".option_hits.jsonl") if use_ev else {}
    print(f"{len(weak)} weak-vote questions (of {len(recs)})", flush=True)

    out_path = f"{stem_path}.compare_{args.variant}.jsonl"
    lock = threading.Lock()
    out = open(out_path, "w", encoding="utf-8")

    def work(q):
        letters = recs[q]["valid_letters"]
        chosen = [x for x in dict.fromkeys(votes[q]) if x]
        user = f"Question:\n{prompts[q]}\n\n"
        user += (f"Earlier attempts chose: {', '.join(f'({c})' for c in chosen)}\n\n" if chosen
                 else "Earlier attempts gave no answer.\n\n")
        system = DECIDE_SYSTEM
        if use_ev:
            system += "\n" + EVIDENCE_SENTENCE
            _, opts = split_options(prompts[q])
            blocks = []
            for c in hits[q]:
                ps = "\n".join(f"[{c}{i}] {h['text']}" for i, h in enumerate(hits[q][c], 1))
                blocks.append(f"Passages for ({c}) {opts.get(c, '')}:\n{ps}")
            user = "\n\n".join(blocks) + "\n\n" + user
        user += f"Valid options: {', '.join(letters)}"
        row = {"question_id": q, "chosen": chosen, "variant": args.variant}
        try:
            raw, reasoning, finish, usage, attempts = chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}], args.temperature, effort)
            row.update(raw=raw, letter=extract_letter(raw, letters), finish_reason=finish, usage=usage,
                       reasoning=reasoning, api_attempts=attempts)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(work, weak))
    out.close()
    print(f"Saved {len(rows)} to {out_path}; errors {sum('error' in r for r in rows)}, "
          f"truncated {sum(r.get('finish_reason') == 'length' for r in rows)}, "
          f"unparsed {sum(r.get('letter') is None for r in rows)}")
    report(recs, votes, weak, stem_path)


def report(recs, votes, weak, stem_path):
    """Accuracy of G and of each finished variant (all questions and weak-vote questions)."""
    b0 = A.load(A.B0_LOG)
    gold = {q: r["gold"] for q, r in recs.items()}
    g = {q: A.vote(v) or "A" for q, v in votes.items()}

    def show(name, final, calls):
        right = {q: f"({final[q]})" == gold[q] for q in recs}
        w = sum(right[q] and not b0[q]["correct"] for q in recs)
        l = sum(b0[q]["correct"] and not right[q] for q in recs)
        gw = sum(right[q] and f"({g[q]})" != gold[q] for q in recs)
        gl = sum(f"({g[q]})" == gold[q] and not right[q] for q in recs)
        wk = sum(right[q] for q in weak) / max(1, len(weak))
        print(f"  {name:10s} {100 * sum(right.values()) / len(recs):5.1f}%  weak-q {100 * wk:5.1f}%  "
              f"vs B0 vote +{w}/-{l} p={A.mcnemar_p(w, l):.3f}  vs G +{gw}/-{gl} p={A.mcnemar_p(gw, gl):.3f}  "
              f"calls mean {calls:.2f}")

    base_calls = {q: len(r["samples"]) + (len(votes[q]) > len([s for s in r["samples"] if s["finish_reason"] != "length"]))
                  for q, r in recs.items()}
    print(f"G (vote + combined salvage): weak-vote questions {len(weak)}")
    show("G", g, sum(base_calls.values()) / len(recs))
    for v in VARIANTS:
        path = f"{stem_path}.compare_{v}.jsonl"
        if not os.path.exists(path):
            continue
        rows = {r["question_id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}
        final = dict(g)
        for q, r in rows.items():
            if r.get("letter"):
                final[q] = r["letter"]
        calls = sum(base_calls[q] + (q in rows) for q in recs) / len(recs)
        assert max(base_calls[q] + (q in rows) for q in recs) <= A.MAX_LLM_CALLS
        show(v, final, calls)


if __name__ == "__main__":
    main()
