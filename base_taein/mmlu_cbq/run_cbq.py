"""Closed-book answer + queries (Call 1) -> hybrid retrieval -> RAG CoT votes (Calls 2-5).

Stages (from base_taein/mmlu_cbq/, design in README section 0):
    python run_cbq.py call1    --split dev   # Call 1 for every question -> logs/call1_<split>.jsonl
    python run_cbq.py retrieve --split dev   # no LLM: hits of hq/h0/dq/d0 -> logs/retrieval_<split>.jsonl
    python run_cbq.py answer   --split dev --arm hq   # Calls 2-5 -> logs/<arm>_<split>.jsonl

Every LLM call: solar-mini4, reasoning_effort "none", max_tokens 4096, temperature --temperature
(1.0). Call 1 is run once and shared by all arms; each arm runs 4 more calls per question, so a
question never gets more than 5 LLM calls in one system. Votes are formed in analyze.py.

Arms (Calls 2-5):
    cb  closed-book, B0 prompt (no retrieval)
    hq  hybrid (dense + BM25, RRF), strings = question prompt + Call 1 queries, B1 prompt
    h0  hybrid, question prompt only
    dq  dense only, question prompt + Call 1 queries
    d0  dense only, question prompt only (the B1 retrieval)
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_improved"))

import run_vote  # noqa: E402  (mmlu_improved, unmodified; puts mmlu_b1 + base_taein on sys.path)
from run_vote import chat_with_retry, llm_messages  # noqa: E402
import config  # noqa: E402  (mmlu_b1)
from run import build_messages, git_commit  # noqa: E402  (mmlu_b1/run.py)
from build_index import embed_batch, normalize  # noqa: E402  (mmlu_b1)
from utils import extract_letter, option_letters  # noqa: E402  (base_taein)

B1_INDEX = config.INDEX_DIR
BM25_DIR = os.path.join(HERE, "index")
LOG_DIR = os.path.join(HERE, "logs")
INPUT = os.path.join(config.BASE_DIR, "data", "mmlu_pro_subset.csv")
ARMS = ("cb", "hq", "h0", "dq", "d0")
RETRIEVAL_ARMS = {"hq": (True, True), "h0": (False, True), "dq": (True, False), "d0": (False, False)}
# arm -> (use Call 1 queries, use BM25)
N_ANSWER = 4                # Calls 2-5
TOP_K = config.TOP_K        # 5
CAND = 50                   # per (string, method) ranked list
RRF_K = 60
EMBED_STRINGS = 32          # strings per embeddings request (B1 batch size)

CALL1_SYSTEM = """You are an expert answering a multiple-choice exam question.
First, list 2-3 short search queries (a few words each) naming the concepts, legal doctrines, theories, or terms needed to solve the question, in exactly this format:
[QUERIES]
- first query
- second query
[/QUERIES]
The queries must not mention option letters or say which option is correct.
Then write "Reasoning:" and solve the question:
- For calculations, write out each step.
- Compare the options carefully and eliminate wrong ones.
Reason concisely, then finish with exactly one final line: [ANSWER]: (X)"""

_QBLOCK = re.compile(r"\[QUERIES\]\s*\n((?:[ \t]*(?:[-*\u2022]|\d+[.)])[^\n]*\n?)+)(?:[ \t]*\[/QUERIES\])?", re.I)
_LEAK = re.compile(r"\([A-J]\)|\boption\s+[A-J]\b|\banswer\b|\bcorrect\b", re.I)


def parse_call1(raw, letters):
    """(letter, queries, queries_ok). The block is the bullet lines after [QUERIES] (the closing
    tag is often left out). The answer is read after the block."""
    m = _QBLOCK.search(raw or "")
    queries = []
    if m:
        for line in m.group(1).splitlines():
            q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip("*\"'` ")
            if q:
                queries.append(q[:200])
        rest = raw[m.end():]
    else:
        rest = raw or ""
    return extract_letter(rest, letters), queries[:3], bool(m) and len(queries) > 0


def load_split(split):
    df = pd.read_csv(INPUT, encoding="utf-8")
    df["question_id"] = df["question_id"].astype(str)
    if split != "all":
        sp = pd.read_csv(run_vote.SPLIT_CSV, dtype=str)
        keep = set(sp.loc[sp["split"] == split, "question_id"])
        df = df[df["question_id"].isin(keep)].reset_index(drop=True)
        assert len(df) == len(keep)
    return df


def read_jsonl(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[r["question_id"]] = r
    return out


def write_meta(path, extra):
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": git_commit(),
            "chat_model": config.CHAT_MODEL, "max_tokens": config.MAX_TOKENS,
            "reasoning_effort": config.REASONING_EFFORT,
            "split_sha256": hashlib.sha256(open(run_vote.SPLIT_CSV, "rb").read()).hexdigest()}
    meta.update(extra)
    with open(os.path.splitext(path)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def run_parallel(items, work, log_path, done, workers):
    """Runs work(qid, prompt) -> record for items not in done; appends records; returns all."""
    lock = threading.Lock()
    out = open(log_path, "a", encoding="utf-8")

    def one(item):
        qid, prompt = item
        if qid in done:
            return done[qid]
        start = time.time()
        rec = work(qid, prompt)
        rec["seconds"] = round(time.time() - start, 2)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{qid}: {rec.get('summary', '')}{' ERROR' if 'error' in rec else ''}", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=workers) as pool:
        recs = list(pool.map(one, items))
    out.close()
    with open(log_path, "w", encoding="utf-8") as f:     # rewrite in input order
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return recs


# ---------------------------------------------------------------- Call 1
def stage_call1(df, args):
    path = os.path.join(LOG_DIR, f"call1_{args.split}.jsonl")
    write_meta(path, {"stage": "call1", "temperature": args.temperature, "system_prompt": CALL1_SYSTEM,
                      "system_prompt_sha256": hashlib.sha256(CALL1_SYSTEM.encode()).hexdigest()})
    done = {q: r for q, r in read_jsonl(path).items() if "error" not in r}

    def work(qid, prompt):
        letters = option_letters(prompt)
        msgs = llm_messages(prompt, letters)
        msgs[0] = {"role": "system", "content": CALL1_SYSTEM}
        rec = {"question_id": qid, "valid_letters": letters, "temperature": args.temperature, "llm_calls": 0}
        try:
            rec["llm_calls"] = 1
            raw, attempts = chat_with_retry(msgs, args.temperature)
            letter, queries, ok = parse_call1(raw, letters)
            rec.update(raw=raw, letter=letter, queries=queries, queries_ok=ok, api_attempts=attempts,
                       summary=f"({letter}) {len(queries)}q")
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec

    recs = run_parallel(list(zip(df["question_id"], df["prompts"].astype(str))), work, path, done, args.workers)
    print(f"call1: {len(recs)} q, errors {sum('error' in r for r in recs)}, "
          f"no queries {sum(not r.get('queries_ok') for r in recs)}, "
          f"unparsed answers {sum(r.get('letter') is None for r in recs)}, "
          f"queries/q mean {np.mean([len(r.get('queries', [])) for r in recs]):.2f}, "
          f"queries with leak words {sum(bool(_LEAK.search(q)) for r in recs for q in r.get('queries', []))}")


# ---------------------------------------------------------------- retrieval (no LLM)
def dense_topk(strings_vecs, cand):
    """Global top-`cand` rows (textbooks then wiki) per query vector, one pass per index."""
    q = strings_vecs.T.astype(np.float32)                    # (dim, S)
    best_s = np.full((0, q.shape[1]), -np.inf, dtype=np.float32)
    best_i = np.zeros((0, q.shape[1]), dtype=np.int64)
    offset = 0
    for kb in config.KBS:
        vec = np.load(os.path.join(B1_INDEX, kb, "vectors.npy"), mmap_mode="r")
        for s in range(0, vec.shape[0], 50000):
            block = np.asarray(vec[s:s + 50000]) @ q                       # (b, S)
            kk = min(cand, block.shape[0])
            part = np.argpartition(-block, kk - 1, axis=0)[:kk]
            sc = np.take_along_axis(block, part, axis=0)
            all_s = np.vstack([best_s, sc])
            all_i = np.vstack([best_i, part + offset + s])
            keep = np.argpartition(-all_s, min(cand, all_s.shape[0]) - 1, axis=0)[:cand]
            best_s = np.take_along_axis(all_s, keep, axis=0)
            best_i = np.take_along_axis(all_i, keep, axis=0)
        offset += vec.shape[0]
        print(f"  dense {kb} done", flush=True)
    order = np.argsort(-best_s, axis=0)
    return np.take_along_axis(best_i, order, axis=0).T, np.take_along_axis(best_s, order, axis=0).T


class BM25:
    def __init__(self):
        from scipy import sparse
        import build_bm25
        self.words = build_bm25.words
        self.mat = sparse.load_npz(os.path.join(BM25_DIR, "bm25.npz")).tocsc()
        self.vocab = json.load(open(os.path.join(BM25_DIR, "bm25_vocab.json"), encoding="utf-8"))
        self.meta = json.load(open(os.path.join(BM25_DIR, "bm25_meta.json"), encoding="utf-8"))

    def top(self, text, cand):
        cols = sorted({self.vocab[w] for w in self.words(text) if w in self.vocab})
        if not cols:
            return []
        scores = np.asarray(self.mat[:, cols].sum(axis=1)).ravel()
        part = np.argpartition(-scores, cand - 1)[:cand]
        part = part[np.argsort(-scores[part])]
        return [int(i) for i in part if scores[i] > 0]


def rrf(lists, k=TOP_K):
    score = {}
    for lst in lists:
        for rank, row in enumerate(lst, 1):
            score[row] = score.get(row, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(score.items(), key=lambda x: -x[1])[:k]


def stage_retrieve(df, args):
    call1 = read_jsonl(os.path.join(LOG_DIR, f"call1_{args.split}.jsonl"))
    assert all(q in call1 and "error" not in call1[q] for q in df["question_id"]), "run call1 first"
    path = os.path.join(LOG_DIR, f"retrieval_{args.split}.jsonl")
    bm = BM25()
    n_tb = bm.meta["n_chunks"]["textbooks"]

    # strings per question: [prompt] + Call 1 queries; embed all in batches of 32 strings
    per_q = [[p] + call1[q]["queries"] for q, p in zip(df["question_id"], df["prompts"].astype(str))]
    flat = [s for ss in per_q for s in ss]
    print(f"retrieve: {len(df)} q, {len(flat)} strings", flush=True)
    batches = [flat[i:i + EMBED_STRINGS] for i in range(0, len(flat), EMBED_STRINGS)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        embs = list(pool.map(lambda b: embed_batch(b, config.EMBED_QUERY_MODEL), batches))
    vecs = normalize([v for e in embs for v in e])
    d_idx, d_sc = dense_topk(vecs, CAND)
    b_lists = [bm.top(s, CAND) for s in flat]
    print("  bm25 done", flush=True)

    need, results, pos = set(), [], 0
    for qid, ss in zip(df["question_id"], per_q):
        dl = [list(map(int, d_idx[pos + j])) for j in range(len(ss))]
        bl = b_lists[pos:pos + len(ss)]
        rec = {"question_id": qid, "strings": ss, "n_queries": len(ss) - 1}
        for arm, (use_q, use_bm) in RETRIEVAL_ARMS.items():
            m = len(ss) if use_q else 1
            lists = dl[:m] + (bl[:m] if use_bm else [])
            rec[arm] = [{"row": r, "rrf": round(s, 5)} for r, s in rrf(lists)]
            need.update(h["row"] for h in rec[arm])
        rec["dense_top1_score"] = float(d_sc[pos][0])
        results.append(rec)
        pos += len(ss)

    texts, offset = {}, 0          # chunk text of the hits only (stream chunks.jsonl)
    for kb in config.KBS:
        with open(os.path.join(B1_INDEX, kb, "chunks.jsonl"), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                row = offset + c["chunk_id"]
                if row in need:
                    texts[row] = {"kb": kb, "chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
                                  "char_start": c["char_start"], "text": c["text"]}
        offset = n_tb
    with open(path, "w", encoding="utf-8") as f:
        for rec in results:
            for arm in RETRIEVAL_ARMS:
                rec[arm] = [dict(texts[h["row"]], **h) for h in rec[arm]]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    write_meta(path, {"stage": "retrieve", "query_embed_model": config.EMBED_QUERY_MODEL, "top_k": TOP_K,
                      "cand_per_list": CAND, "rrf_k": RRF_K, "bm25": bm.meta, "arms": RETRIEVAL_ARMS})
    print(f"retrieve: saved {path}")


# ---------------------------------------------------------------- Calls 2-5
def stage_answer(df, args):
    path = os.path.join(LOG_DIR, f"{args.arm}_{args.split}.jsonl")
    hits = {} if args.arm == "cb" else read_jsonl(os.path.join(LOG_DIR, f"retrieval_{args.split}.jsonl"))
    system = config.LLM_ONLY_SYSTEM if args.arm == "cb" else config.SYSTEM_B1
    write_meta(path, {"stage": "answer", "arm": args.arm, "n": N_ANSWER, "temperature": args.temperature,
                      "system_prompt": system,
                      "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest()})
    done = {q: r for q, r in read_jsonl(path).items()
            if "error" not in r and len(r.get("samples", [])) == N_ANSWER}

    def work(qid, prompt):
        letters = option_letters(prompt)
        rec = {"question_id": qid, "arm": args.arm, "valid_letters": letters,
               "temperature": args.temperature, "llm_calls": 0, "samples": []}
        try:
            if args.arm == "cb":
                msgs = llm_messages(prompt, letters)
            else:
                h = hits[qid][args.arm]
                rec["retrieved"] = [{k: x[k] for k in ("kb", "chunk_id", "doc_id", "rrf")} for x in h]
                msgs = build_messages(prompt, letters, h)
            for _ in range(N_ANSWER):
                rec["llm_calls"] += 1
                raw, attempts = chat_with_retry(msgs, args.temperature)
                rec["samples"].append({"raw": raw, "letter": extract_letter(raw, letters), "api_attempts": attempts})
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["summary"] = "".join(s["letter"] or "-" for s in rec["samples"])
        return rec

    recs = run_parallel(list(zip(df["question_id"], df["prompts"].astype(str))), work, path, done, args.workers)
    print(f"{args.arm}: {len(recs)} q, errors {sum('error' in r for r in recs)}, "
          f"unparsed samples {sum(s['letter'] is None for r in recs for s in r['samples'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["call1", "retrieve", "answer"])
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)
    df = load_split(args.split)
    if args.limit:
        df = df.head(args.limit)
        args.split = f"{args.split}{args.limit}"
    if args.stage == "call1":
        stage_call1(df, args)
    elif args.stage == "retrieve":
        stage_retrieve(df, args)
    else:
        assert args.arm, "--arm required"
        stage_answer(df, args)


if __name__ == "__main__":
    main()
