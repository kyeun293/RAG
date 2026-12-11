"""G with the front v5 output used in the agent calls (FG), and FG with per-option passages in the salvage
call restricted to the front domain (FGOE). README 3.6.

    python front_g.py --variant FG --output logs/fg_dev.jsonl              # 3 reasoning calls per question
    python front_g.py --variant FG --output logs/fg_dev.jsonl --salvage    # 1 combined salvage call if any cut

Front = logs/front_v5_run1_dev.jsonl (1 call per question, already made; plan = domain, concepts, queries).
How the plan is used (all agent calls: 3 reasoning low T=1.0 + combined salvage none T=1.0):
- system: the B0 system prompt with "You are an expert" -> "You are an expert in <domain>".
- user: "Key concepts (...): c1; c2; ..." line before the question.
- FGOE salvage only: per-option passages (B1 index, query = stem + one option, top 2 per option, textbooks +
  wiki as ../mmlu_rag2/option_compare.option_hits) taken only from documents of the front domain
  (textbook `domain`, wiki `domains`); put before the question with EVIDENCE_SENTENCE as salvage.py does.
A plan without a domain uses the plain B0 system prompt and unfiltered retrieval; no concepts -> no line.
The queries of the plan are not used. Calls per question: front 1 + reasoning 3 + salvage <= 1 = max 5.
Log formats follow gen3.py (read by ../mmlu_bookrag_plus/compare_runs.py).
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_rag2"))
from option_compare import EVIDENCE_SENTENCE, split_options   # noqa: E402  (not modified)
from run_gen import SPLIT_CSV, chat, config, llm_messages     # noqa: E402
from salvage import COMBINED_PROMPT                            # noqa: E402
from utils import extract_letter, option_letters               # noqa: E402

FRONT_LOG = os.path.join(HERE, "logs", "front_v5_run1_dev.jsonl")
CONCEPT_LINE = "Key concepts (from a preprocessing step; they may be incomplete or off-target): {}"
K = 2


def messages_for(question, letters, plan):
    m = llm_messages(question, letters)
    if plan.get("domain"):
        assert m[0]["content"].startswith("You are an expert answering")
        m[0] = {"role": "system", "content": m[0]["content"].replace(
            "You are an expert", f"You are an expert in {plan['domain']}", 1)}
    if plan.get("concepts"):
        m[-1] = {"role": "user", "content": CONCEPT_LINE.format("; ".join(plan["concepts"])) + "\n\n"
                 + m[-1]["content"]}
    return m


def domain_option_hits(todo, prompts, plans, path):
    """{qid: {letter: [hits]}}: option_compare.option_hits with chunks outside the front domain masked."""
    hits = {}
    if os.path.exists(path):
        hits = {r["question_id"]: r["hits"] for r in map(json.loads, open(path, encoding="utf-8"))}
    todo = [q for q in todo if q not in hits]
    if not todo:
        return hits
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_b1"))
    from b1_retriever import B1Retriever
    from build_index import embed_batch, normalize
    retriever = B1Retriever(["textbooks", "wiki"])
    doc_dom = {}
    for ix in retriever.indexes.values():
        for d in map(json.loads, open(os.path.join(ix.dir, "docs.jsonl"), encoding="utf-8")):
            doc_dom[d["doc_id"]] = {x.lower() for x in (d.get("domains") or [d.get("domain")]) if x}
    masks = {}   # (kb, domain) -> bool array over chunks
    for kb, ix in retriever.indexes.items():
        docs = np.array([c[0] for c in ix.chunks])
        for dom in ["law", "psychology", "business", "philosophy", "history"]:
            keep = {d for d, s in doc_dom.items() if dom in s}
            masks[kb, dom] = np.isin(docs, list(keep))
    with open(path, "a", encoding="utf-8") as f:
        for n, q in enumerate(todo, 1):
            dom = plans[q].get("domain")
            stem, opts = split_options(prompts[q])
            letters = list(opts)
            qv = normalize(embed_batch([f"{stem}\n{opts[c]}" for c in letters], config.EMBED_QUERY_MODEL))
            per = {c: [] for c in letters}
            for kb, ix in retriever.indexes.items():
                scores = np.asarray(ix.vectors @ qv.T)
                if dom:
                    scores[~masks[kb, dom]] = -np.inf
                for j, c in enumerate(letters):
                    col = scores[:, j]
                    top = np.argpartition(-col, K)[:K]
                    per[c] += [(float(col[i]), kb, int(i)) for i in top if np.isfinite(col[i])]
            h = {}
            for c in letters:
                best = sorted(per[c], key=lambda t: -t[0])[:K]
                h[c] = [{"kb": kb, "chunk_id": i, "doc_id": retriever.indexes[kb].chunks[i][0],
                         "score": round(s, 4), "text": retriever.indexes[kb].chunks[i][2]} for s, kb, i in best]
            hits[q] = h
            f.write(json.dumps({"question_id": q, "domain": dom, "hits": h}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"retrieved {n}/{len(todo)}", flush=True)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["FG", "FGOE"], required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--salvage", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv"), dtype={"question_id": str})
    split = pd.read_csv(SPLIT_CSV, dtype=str)
    dev = set(split.loc[split["split"] == "dev", "question_id"])
    df = df[df["question_id"].isin(dev)].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    rows = {r.question_id: r for r in df.itertuples()}
    plans = {r["question_id"]: r["plan"] for r in map(json.loads, open(FRONT_LOG, encoding="utf-8"))}
    assert set(rows) <= set(plans), "front log lacks questions"
    out_path = (os.path.splitext(args.output)[0] + ".salvage_all.jsonl") if args.salvage else args.output
    done = set()
    if os.path.exists(out_path):
        done = {r["question_id"] for r in map(json.loads, open(out_path, encoding="utf-8")) if "error" not in r}
    lock = threading.Lock()

    def gen(qid):
        row = rows[qid]
        question = str(row.prompts)
        letters = option_letters(question)
        rec = {"question_id": qid, "variant": args.variant, "model": config.CHAT_MODEL, "temperature": 1.0,
               "reasoning_effort": "low", "valid_letters": letters, "front_calls": 1,
               "front_domain": plans[qid].get("domain"), "llm_calls": 0, "samples": []}
        try:
            m = messages_for(question, letters, plans[qid])
            for _ in range(3):
                rec["llm_calls"] += 1
                raw, reasoning, finish, usage, attempts = chat(m, 1.0, "low")
                rec["samples"].append({"raw": raw, "letter": extract_letter(raw, letters), "reasoning": reasoning,
                                       "finish_reason": finish, "usage": usage, "api_attempts": attempts})
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["gold"], rec["category"] = str(row.answers).strip(), str(row.category)   # evaluation only
        return rec

    def salv(rec):
        qid, letters = rec["question_id"], rec["valid_letters"]
        question = str(rows[qid].prompts)
        cut = [j for j, s in enumerate(rec["samples"]) if s["finish_reason"] == "length"]
        attempts_txt = "\n".join(f"<attempt {k}>\n{rec['samples'][j]['reasoning'] or ''}\n</attempt {k}>"
                                 for k, j in enumerate(cut, 1))
        m = messages_for(question, letters, plans[qid])
        if args.variant == "FGOE":
            _, opts = split_options(question)
            blocks = ["Passages for ({}) {}:\n{}".format(c, opts.get(c, ""), "\n".join(
                f"[{c}{n}] {h['text']}" for n, h in enumerate(hits[qid][c], 1))) for c in hits[qid]]
            m[0] = {"role": "system", "content": m[0]["content"] + "\n" + EVIDENCE_SENTENCE}
            m[-1] = {"role": "user", "content": "\n\n".join(blocks) + "\n\n" + m[-1]["content"]}
        m[-1] = {"role": "user", "content": m[-1]["content"] + "\n\n" + COMBINED_PROMPT.format(attempts=attempts_txt)}
        r = {"question_id": qid, "sample": cut}
        try:
            raw, _, finish, usage, attempts = chat(m, 1.0, "none")
            r.update(raw=raw, letter=extract_letter(raw, letters), finish_reason=finish, usage=usage,
                     api_attempts=attempts)
        except Exception as exc:
            r["error"] = f"{type(exc).__name__}: {exc}"
        return r

    hits = {}
    if args.salvage:
        recs = [json.loads(l) for l in open(args.output, encoding="utf-8")]
        recs = {r["question_id"]: r for r in recs if "error" not in r}
        assert len(recs) == len(rows), f"{len(rows) - len(recs)} questions lack reasoning samples"
        jobs = [r for q, r in recs.items() if q not in done and any(s["finish_reason"] == "length" for s in r["samples"])]
        if args.variant == "FGOE":
            hits = domain_option_hits([r["question_id"] for r in jobs],
                                      {q: str(r.prompts) for q, r in rows.items()}, plans,
                                      os.path.splitext(args.output)[0] + ".option_hits.jsonl")
        fn = salv
    else:
        jobs = [q for q in rows if q not in done]
        fn = gen
    print(f"{len(jobs)} jobs ({len(done)} done)", flush=True)
    meta = {"variant": args.variant, "salvage": args.salvage, "front_log": FRONT_LOG, "model": config.CHAT_MODEL,
            "max_tokens": config.MAX_TOKENS, "concept_line": CONCEPT_LINE, "k_per_option": K,
            "example": messages_for("Q?\n(A) a\n(B) b", ["A", "B"], {"domain": "law", "concepts": ["x", "y"]})}
    with open(os.path.splitext(out_path)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    out = open(out_path, "a", encoding="utf-8")

    def work(job):
        r = fn(job)
        with lock:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{r['question_id']}: {[s.get('letter') for s in r.get('samples', [])] or r.get('letter')}"
                  + (f" ERROR {r['error']}" if "error" in r else ""), flush=True)
        return "error" not in r

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok = list(pool.map(work, jobs))
    out.close()
    print(f"done: {sum(ok)}/{len(jobs)} ok", flush=True)
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
