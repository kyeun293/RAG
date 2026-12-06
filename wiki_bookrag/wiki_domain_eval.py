"""Wiki-KB based domain signal (no benchmark data): compare a question embedding with each domain's
Wikipedia index and evaluate it alone and combined with the LLM router scores.

  py wiki_domain_eval.py --input sample_questions.csv --llm-cache domain_scores_v4_indep.jsonl

Signals (5 wiki domains; Ewha stays rule-routed):
  title@k : mean of the top-k cosine similarities between the question and the domain's doc-title vectors
  chunk@N : global top-N chunks over all domains, similarity-weighted vote per domain
Question embeddings are cached in --emb-cache so re-runs make no API calls.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import config
import domain_router as dr
import llm

WIKI = ["business", "history", "law", "philosophy", "psychology"]
LLM_IDX = [dr.DOMAINS.index(d.capitalize()) for d in WIKI]       # router order -> WIKI order


def unit(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


def embed_questions(df, ids, path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                cache[o["qid"]] = o["v"]
    todo = [i for i, q in enumerate(ids) if q not in cache]
    if todo:
        texts = [dr._router_input(str(df.iloc[i]["prompts"])) for i in todo]
        vecs = llm.embed(texts, config.EMBED_QUERY_MODEL)
        with open(path, "a", encoding="utf-8") as f:
            for i, v in zip(todo, vecs):
                cache[ids[i]] = v
                f.write(json.dumps({"qid": ids[i], "v": v}) + "\n")
    return unit([cache[q] for q in ids])


def title_scores(Q, root, ks):
    out = {k: np.zeros((len(Q), len(WIKI))) for k in ks}
    for j, d in enumerate(WIKI):
        T = unit(np.load(os.path.join(root, d, "title_vecs.npy")))
        S = Q @ T.T
        S.sort(axis=1)
        for k in ks:
            out[k][:, j] = S[:, -k:].mean(axis=1)
    return out


def chunk_scores(Q, root, ns, block=50000):
    """global top-N chunks over all domains -> similarity-weighted domain vote."""
    nmax = max(ns)
    best_s = np.full((len(Q), 0), -1.0, dtype=np.float32)
    best_d = np.zeros((len(Q), 0), dtype=np.int64)
    t0 = time.time()
    for j, d in enumerate(WIKI):
        V = np.load(os.path.join(root, d, "vecs.npy"), mmap_mode="r")
        for s in range(0, len(V), block):
            S = Q @ np.asarray(V[s:s + block], dtype=np.float32).T
            k = min(nmax, S.shape[1])
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
            best_s = np.concatenate([best_s, np.take_along_axis(S, idx, 1)], 1)
            best_d = np.concatenate([best_d, np.full(idx.shape, j)], 1)
            keep = np.argsort(-best_s, axis=1)[:, :nmax]
            best_s, best_d = np.take_along_axis(best_s, keep, 1), np.take_along_axis(best_d, keep, 1)
    secs = (time.time() - t0) / len(Q)
    out = {}
    for n in ns:
        v = np.zeros((len(Q), len(WIKI)))
        for j in range(len(WIKI)):
            v[:, j] = np.where(best_d[:, :n] == j, best_s[:, :n], 0).sum(1)
        out[n] = v
    return out, secs


def topk_hit(scores, gold, k):
    order = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean([g in o for g, o in zip(gold, order)]))


def softmax(x, T):
    x = np.asarray(x, dtype=float) / T
    x -= x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="sample_questions.csv")
    ap.add_argument("--llm-cache", default="domain_scores_v4_indep.jsonl")
    ap.add_argument("--emb-cache", default="question_emb_cache.jsonl")
    ap.add_argument("--index-root", default=config.INDEX_ROOT)
    ap.add_argument("--fixed", default="", help="signal,Tw,w chosen beforehand, e.g. title@1,0.01,0.5")
    ap.add_argument("--max-errors", type=int, default=40)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    df = pd.read_csv(args.input, encoding="utf-8")
    df = df[df["category"].str.lower().isin(WIKI)].reset_index(drop=True)
    ids = df["question_id"].astype(str).tolist()
    gold = np.array([WIKI.index(c) for c in df["category"].str.lower()])

    llm_recs = {}
    with open(args.llm_cache, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            llm_recs[o["qid"]] = o
    L = np.array([np.array(llm_recs[q]["scores"])[LLM_IDX] if llm_recs.get(q, {}).get("scores")
                  else np.zeros(len(WIKI)) for q in ids], dtype=float)

    Q = embed_questions(df, ids, args.emb_cache)
    print(f"n={len(ids)} (wiki domains only; Ewha is rule-routed)\n")

    sig = {"LLM": L}
    for k, v in title_scores(Q, args.index_root, (1, 5, 20)).items():
        sig[f"title@{k}"] = v
    ch, secs = chunk_scores(Q, args.index_root, (20, 50, 100))
    for n, v in ch.items():
        sig[f"chunk@{n}"] = v
    print(f"(chunk scan over all domains: {secs:.2f}s per question, no retrieval-index cache)\n")

    print("[single signal]  top-1 / top-2 / top-3")
    for name, s in sig.items():
        print(f"  {name:10s} {topk_hit(s, gold, 1):.3f} / {topk_hit(s, gold, 2):.3f} / {topk_hit(s, gold, 3):.3f}")

    print("\n[LLM + wiki]  combined = softmax(LLM/20) + w * softmax(wiki/Tw)")
    pl = softmax(L, 20.0)
    rows = []
    for name in [n for n in sig if n != "LLM"]:
        W = sig[name]
        W = W / (W.sum(1, keepdims=True) + 1e-9) if name.startswith("chunk") else W
        for Tw in ((0.01, 0.02, 0.05) if name.startswith("title") else (0.05, 0.1, 0.2)):
            pw = softmax(W, Tw)
            for w in (0.5, 1.0, 2.0):
                c = pl + w * pw
                rows.append(dict(signal=name, Tw=Tw, w=w, top1=topk_hit(c, gold, 1),
                                 top2=topk_hit(c, gold, 2), top3=topk_hit(c, gold, 3)))
    res = pd.DataFrame(rows).sort_values(["top1", "top2"], ascending=False)
    print(res.head(10).round(3).to_string(index=False))
    if args.fixed:
        sname, sTw, sw = args.fixed.split(",")
        f = res[(res.signal == sname) & np.isclose(res.Tw, float(sTw)) & np.isclose(res.w, float(sw))]
        print(f"\n[fixed combo chosen on the sample: {args.fixed}]")
        print(f.round(3).to_string(index=False))

    print("\n[union: search LLM top-1, plus wiki top-1 when they disagree]")
    lt = L.argmax(1)
    for name in [n for n in sig if n != "LLM"]:
        wt = sig[name].argmax(1)
        hit = np.mean((lt == gold) | (wt == gold))
        print(f"  {name:10s} hit={hit:.3f}  avg #domains={np.mean(1 + (lt != wt)):.2f}")

    best = res.iloc[0]
    W = sig[best.signal]
    W = W / (W.sum(1, keepdims=True) + 1e-9) if best.signal.startswith("chunk") else W
    c = pl + best.w * softmax(W, best.Tw)
    bad = np.where(c.argmax(1) != gold)[0]
    print(f"\n[remaining top-1 errors with best combo: {best.signal}, Tw={best.Tw}, w={best.w}]")
    for i in bad[:args.max_errors]:
        print(f"  {WIKI[gold[i]]:10s} -> {WIKI[c[i].argmax()]:10s} | "
              + str(df.iloc[i]["prompts"]).replace("\n", " ")[:110])


if __name__ == "__main__":
    main()
