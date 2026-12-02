"""Offline BookIndex construction over the downloaded OpenStax books.

    python download.py         # once: fetch books into data/raw/
    python index.py            # tree + Solar passage embeddings (cached per chunk)

Outputs (index/):
    tree.json        document tree T (book > chapter > section > chunk)
    node_vecs.npz    Solar embeddings of the chunks (ids, vecs, text hashes)
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
import llm
from tree import build_tree, leaves, path_of

P = lambda name: os.path.join(config.INDEX_DIR, name)  # noqa: E731


def passage(tree, n):
    return f"{path_of(tree, n['id'], short=True)}\n{n['text']}"


def _h(s):
    return hashlib.md5(s.encode()).hexdigest()[:12]


def _embed_batch(texts):
    for attempt in range(8):
        try:
            return llm.embed(texts, config.EMBED_PASSAGE_MODEL, batch_size=len(texts))
        except Exception as exc:   # rate limit / transient
            if attempt == 7:
                raise
            wait = min(60, 3 * 2 ** attempt) + random.random() * 2
            print(f"  embed retry in {wait:.0f}s ({type(exc).__name__})", flush=True)
            time.sleep(wait)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(config.INDEX_DIR, exist_ok=True)

    tree = build_tree()
    with open(P("tree.json"), "w", encoding="utf-8") as f:
        json.dump(tree, f, ensure_ascii=False)
    units = leaves(tree)
    passages = [passage(tree, n) for n in units]
    hashes = [_h(p) for p in passages]
    print(f"tree: {len(units)} chunks, {sum(map(len, passages)) / 1e6:.1f}M chars")

    cache = {}
    if os.path.exists(P("node_vecs.npz")):
        old = np.load(P("node_vecs.npz"))
        cache = {str(h): v for h, v in zip(old["hashes"], old["vecs"])}
    todo = [i for i, h in enumerate(hashes) if h not in cache]
    print(f"embeddings: {len(units) - len(todo)} cached, {len(todo)} to embed")

    batches = [todo[s:s + args.batch] for s in range(0, len(todo), args.batch)]
    t0, done = time.time(), 0

    def work(b):
        return b, _embed_batch([passages[i] for i in b])

    def save():
        ids = [n["id"] for n in units]
        have = [i for i, h in enumerate(hashes) if h in cache]
        np.savez(P("node_vecs.npz"),
                 ids=np.array([ids[i] for i in have]),
                 hashes=np.array([hashes[i] for i in have]),
                 vecs=np.asarray([cache[hashes[i]] for i in have], dtype=np.float32))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k, (b, vecs) in enumerate(pool.map(work, batches), 1):
            for i, v in zip(b, vecs):
                cache[hashes[i]] = np.asarray(v, dtype=np.float32)
            done += len(b)
            if k % 10 == 0 or k == len(batches):
                save()   # checkpoint
                rate = done / max(1e-6, time.time() - t0)
                print(f"  {done}/{len(todo)} embedded ({rate:.0f}/s)", flush=True)
    save()
    print("node_vecs.npz saved")


if __name__ == "__main__":
    main()
