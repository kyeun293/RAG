"""Step 2: documents -> 500/100 character chunks -> solar-embedding-2-passage vectors.

    python build_index.py --kb textbooks [--workers 2]
    python build_index.py --kb wiki      [--workers 2]   # ~1.1M chunks, resumable

Output in index/<kb>/:
    chunks.jsonl     one line per chunk: {chunk_id, doc_id, char_start, text}
    docs.jsonl       document metadata (no text)
    shards/*.npy     float32 vectors per SHARD_SIZE chunks (checkpoints; deleted at the end
                     unless --keep-shards)
    vectors.npy      L2-normalized float32 matrix [n_chunks, dim], row i = chunk_id i
    build_meta.json  models, chunk settings, input hash, counts

Chunking is base_taein retriever.chunk_fixed(text, 500, 100) applied to each document
separately, so no chunk crosses a document boundary. Chunks get no title prefix.
Embedding: same model and batch size (32) as base_taein; unlike base_taein, finished
shards are saved as they complete and rate-limit/connection errors are retried, so an
interrupted build continues where it stopped (just run the same command again).
"""
import argparse
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import openai

import config

SHARD_SIZE = 4096           # chunks per checkpoint file (= 128 API batches of 32)
_RETRY = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
          openai.InternalServerError)


def embed_batch(texts, model, max_attempts=10):
    """One embeddings request with backoff on 429 / connection / 5xx errors."""
    for attempt in range(max_attempts):
        try:
            response = config.base_llm.get_client().embeddings.create(
                model=model, input=texts, encoding_format="float")
            return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
        except _RETRY:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(120, 2 * 2 ** attempt) + random.random() * 2)


def normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def make_chunks(docs_path, size, overlap):
    """[(doc_id, char_start, text)] for every document, in file order."""
    step = size - overlap
    chunks, docs = [], []
    with open(docs_path, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = doc.pop("text")
            pieces = config.chunk_fixed(text, size, overlap)
            # chunk_fixed only skips all-whitespace windows; extracted text has none,
            # so piece i starts at i * step. Checked here because char_start is logged.
            for i, piece in enumerate(pieces):
                start = i * step
                assert text[start:start + size].strip() == piece, (doc["doc_id"], i)
                chunks.append((doc["doc_id"], start, piece))
            doc.update(chars=len(text), n_chunks=len(pieces))
            docs.append(doc)
    return chunks, docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", choices=config.KBS, required=True)
    ap.add_argument("--docs", default=None, help="default: data/docs_<kb>.jsonl")
    ap.add_argument("--index-dir", default=None, help="default: index/<kb>")
    ap.add_argument("--workers", type=int, default=2, help="parallel shards (API concurrency)")
    ap.add_argument("--limit-docs", type=int, default=None, help="first N documents (quick test)")
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args()

    docs_path = args.docs or os.path.join(config.DATA_DIR, f"docs_{args.kb}.jsonl")
    out_dir = args.index_dir or os.path.join(config.INDEX_DIR, args.kb)
    shard_dir = os.path.join(out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    with open(docs_path, "rb") as f:
        docs_sha = hashlib.sha256(f.read()).hexdigest()
    if args.limit_docs:                          # quick test: write a truncated docs file
        tmp = os.path.join(out_dir, "docs_subset.jsonl")
        with open(docs_path, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
            for i, line in enumerate(src):
                if i >= args.limit_docs:
                    break
                dst.write(line)
        docs_path = tmp
    chunks, docs = make_chunks(docs_path, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"{len(docs)} documents -> {len(chunks):,} chunks")

    # The chunk list fixes the meaning of every shard; refuse to mix shards from another list.
    chunk_hash = hashlib.sha256()
    for doc_id, start, text in chunks:
        chunk_hash.update(f"{doc_id}\t{start}\t{text}\n".encode("utf-8"))
    meta = {"kb": args.kb, "docs_file": os.path.abspath(docs_path), "docs_sha256": docs_sha,
            "limit_docs": args.limit_docs, "chunks_sha256": chunk_hash.hexdigest(),
            "n_docs": len(docs), "n_chunks": len(chunks), "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP, "embed_model": config.EMBED_PASSAGE_MODEL,
            "embed_batch": config.EMBED_BATCH, "shard_size": SHARD_SIZE}
    meta_path = os.path.join(out_dir, "build_meta.json")
    if os.path.exists(meta_path):
        old = json.load(open(meta_path, encoding="utf-8"))
        if old.get("chunks_sha256") != meta["chunks_sha256"]:
            raise SystemExit(f"{out_dir} holds an index for a different chunk list; "
                             "remove it or use --index-dir.")
        if old.get("status") == "complete" and os.path.exists(os.path.join(out_dir, "vectors.npy")):
            print(f"{out_dir} is already complete; nothing to do.")
            return
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(dict(meta, status="building"), f, indent=1)

    with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for i, (doc_id, start, text) in enumerate(chunks):
            f.write(json.dumps({"chunk_id": i, "doc_id": doc_id, "char_start": start,
                                "text": text}, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "docs.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    n_shards = (len(chunks) + SHARD_SIZE - 1) // SHARD_SIZE
    todo = [s for s in range(n_shards)
            if not os.path.exists(os.path.join(shard_dir, f"{s:05d}.npy"))]
    print(f"shards: {n_shards} total, {n_shards - len(todo)} done, {len(todo)} to embed")
    lock, done, t0 = threading.Lock(), [n_shards - len(todo)], time.time()

    def work(s):
        texts = [c[2] for c in chunks[s * SHARD_SIZE:(s + 1) * SHARD_SIZE]]
        vecs = []
        for b in range(0, len(texts), config.EMBED_BATCH):
            vecs.extend(embed_batch(texts[b:b + config.EMBED_BATCH], config.EMBED_PASSAGE_MODEL))
        arr = normalize(vecs)
        assert arr.shape[0] == len(texts)
        path = os.path.join(shard_dir, f"{s:05d}.npy")
        np.save(path + ".tmp.npy", arr)
        os.replace(path + ".tmp.npy", path)          # a shard file exists only when complete
        with lock:
            done[0] += 1
            rate = (time.time() - t0) / max(1, done[0] - (n_shards - len(todo)))
            print(f"shard {s + 1}/{n_shards} saved ({done[0]}/{n_shards}, "
                  f"~{rate * (n_shards - done[0]) / 60:.0f} min left)", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(work, todo))

    # Concatenate shards into one memory-mapped file (avoids holding two copies in RAM).
    first = np.load(os.path.join(shard_dir, "00000.npy"), mmap_mode="r")
    out_path = os.path.join(out_dir, "vectors.npy")
    vectors = np.lib.format.open_memmap(out_path + ".tmp.npy", mode="w+", dtype=np.float32,
                                        shape=(len(chunks), first.shape[1]))
    for s in range(n_shards):
        part = np.load(os.path.join(shard_dir, f"{s:05d}.npy"))
        vectors[s * SHARD_SIZE:s * SHARD_SIZE + len(part)] = part
    vectors.flush()
    dim = int(first.shape[1])
    del vectors, first
    os.replace(out_path + ".tmp.npy", out_path)
    if not args.keep_shards:
        for s in range(n_shards):
            os.remove(os.path.join(shard_dir, f"{s:05d}.npy"))
        os.rmdir(shard_dir)
    meta.update(status="complete", dim=dim,
                completed=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"saved {out_path} [{len(chunks)}, {dim}]")


if __name__ == "__main__":
    main()
