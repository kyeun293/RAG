"""Step 2: tree sections -> leaf chunks -> solar-embedding-2-passage vectors.

    python build_tree_index.py --kb textbooks [--workers 2] [--dry-run]
    python build_tree_index.py --kb wiki      [--workers 2]          # resumable

Chunks (tree leaves) never cross a section boundary, except that a section with less than
SECTION_MIN_CHARS of text (often a heading with no body before its first subsection) is
joined to the next section of the same document and takes that section's path. A section
longer than CHUNK_MAX_CHARS is cut at line ends (sentence ends inside a very long line).
Each chunk is embedded as "<document title> > <path>\\n<text>" (the breadcrumb is also shown
to the LLM), unlike B1, whose 500-character windows carry no title.

Output in index/<kb>/:
    chunks.jsonl     {chunk_id, doc_id, sec, path, part, text}; `sec` numbers the (merged)
                     section, so chunks with the same sec are one tree leaf's parts
    docs.jsonl       document metadata (doc_id, kb, doc_title, domain / domains)
    vectors.npy      L2-normalized float32 [n_chunks, dim]
    build_meta.json  settings, input hash, counts
Embedding requests, retry and sharding are those of mmlu_b1/build_index.py.
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import bookrag_config as cfg
from build_index import SHARD_SIZE, embed_batch, normalize   # mmlu_b1/build_index.py

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_long(text, limit):
    """Cut text into pieces <= limit at line ends; a line longer than limit at sentence ends;
    a sentence longer than limit hard."""
    units = []
    for line in text.split("\n"):
        if len(line) <= limit:
            units.append(line)
            continue
        for sent in _SENT.split(line):
            while len(sent) > limit:
                units.append(sent[:limit])
                sent = sent[limit:]
            units.append(sent)
    pieces, cur = [], ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > limit:
            pieces.append(cur)
            cur = u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur.strip():
        pieces.append(cur)
    return pieces


def breadcrumb(doc_title, path):
    return " > ".join([doc_title] + [p for p in path if p])


def make_chunks(sections_path):
    """-> chunks [(doc_id, sec, path, part, text)], docs [meta]"""
    chunks, docs, sec_no = [], {}, 0

    def emit(doc_id, path, text):
        nonlocal sec_no
        for part, piece in enumerate(split_long(text.strip(), cfg.CHUNK_MAX_CHARS)):
            chunks.append((doc_id, sec_no, path, part, piece))
        sec_no += 1

    carry, last = None, None                       # carry = (doc_id, text) of a short section
    with open(sections_path, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s["doc_id"] not in docs:
                if carry is not None:              # short tail of the previous document
                    emit(carry[0], last[1], carry[1])
                carry, last = None, None
                docs[s["doc_id"]] = {k: s[k] for k in ("doc_id", "kb", "doc_title", "domain", "domains")
                                     if k in s}
            text = s["text"].strip()
            if carry is not None:
                text = carry[1] + "\n" + text if text else carry[1]
                carry = None
            if len(text) < cfg.SECTION_MIN_CHARS:
                carry = (s["doc_id"], text)
                last = (s["doc_id"], s["path"])
                continue
            emit(s["doc_id"], s["path"], text)
            last = (s["doc_id"], s["path"])
    if carry is not None and carry[1].strip():
        emit(carry[0], last[1], carry[1])
    return chunks, list(docs.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", choices=cfg.KBS, required=True)
    ap.add_argument("--sections", default=None, help="default: data/sections_<kb>.jsonl")
    ap.add_argument("--index-dir", default=None, help="default: index/<kb>")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="write chunks and stop (no API call)")
    args = ap.parse_args()

    sections_path = args.sections or os.path.join(cfg.DATA_DIR, f"sections_{args.kb}.jsonl")
    out_dir = args.index_dir or os.path.join(cfg.INDEX_DIR, args.kb)
    shard_dir = os.path.join(out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    chunks, docs = make_chunks(sections_path)
    titles = {d["doc_id"]: d["doc_title"] for d in docs}
    inputs = [f"{breadcrumb(titles[c[0]], c[2])}\n{c[4]}" for c in chunks]
    sizes = sorted(len(c[4]) for c in chunks)
    print(f"{len(docs)} documents -> {len(chunks):,} chunks, {sum(sizes):,} chars "
          f"(median {sizes[len(sizes) // 2]}, max {sizes[-1]}); "
          f"{len({(c[0], c[1]) for c in chunks}):,} leaf sections")

    chunk_hash = hashlib.sha256()
    for text in inputs:
        chunk_hash.update(text.encode("utf-8") + b"\n")
    meta = {"kb": args.kb, "sections_file": os.path.abspath(sections_path),
            "sections_sha256": hashlib.sha256(open(sections_path, "rb").read()).hexdigest(),
            "inputs_sha256": chunk_hash.hexdigest(), "n_docs": len(docs), "n_chunks": len(chunks),
            "chunk_max_chars": cfg.CHUNK_MAX_CHARS, "section_min_chars": cfg.SECTION_MIN_CHARS,
            "embed_model": cfg.b1.EMBED_PASSAGE_MODEL, "embed_batch": cfg.b1.EMBED_BATCH,
            "embed_input": "breadcrumb + newline + chunk text", "shard_size": SHARD_SIZE}
    meta_path = os.path.join(out_dir, "build_meta.json")
    if os.path.exists(meta_path):
        old = json.load(open(meta_path, encoding="utf-8"))
        if old.get("inputs_sha256") != meta["inputs_sha256"]:
            raise SystemExit(f"{out_dir} holds an index for different chunks; remove it or use --index-dir.")
        if old.get("status") == "complete" and os.path.exists(os.path.join(out_dir, "vectors.npy")):
            print(f"{out_dir} is already complete; nothing to do.")
            return
    with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for i, (doc_id, sec, path, part, text) in enumerate(chunks):
            f.write(json.dumps({"chunk_id": i, "doc_id": doc_id, "sec": sec, "path": path, "part": part,
                                "text": text}, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "docs.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(dict(meta, status="dry-run" if args.dry_run else "building"), f, indent=1)
    if args.dry_run:
        print(f"dry run: chunks written to {out_dir}; no embedding")
        return

    n_shards = (len(chunks) + SHARD_SIZE - 1) // SHARD_SIZE
    todo = [s for s in range(n_shards) if not os.path.exists(os.path.join(shard_dir, f"{s:05d}.npy"))]
    print(f"shards: {n_shards} total, {n_shards - len(todo)} done, {len(todo)} to embed")
    lock, done, t0 = threading.Lock(), [n_shards - len(todo)], time.time()

    def work(s):
        texts = inputs[s * SHARD_SIZE:(s + 1) * SHARD_SIZE]
        vecs = []
        for b in range(0, len(texts), cfg.b1.EMBED_BATCH):
            vecs.extend(embed_batch(texts[b:b + cfg.b1.EMBED_BATCH], cfg.b1.EMBED_PASSAGE_MODEL))
        arr = normalize(vecs)
        assert arr.shape[0] == len(texts)
        path = os.path.join(shard_dir, f"{s:05d}.npy")
        np.save(path + ".tmp.npy", arr)
        os.replace(path + ".tmp.npy", path)
        with lock:
            done[0] += 1
            rate = (time.time() - t0) / max(1, done[0] - (n_shards - len(todo)))
            print(f"shard {s + 1}/{n_shards} saved ({done[0]}/{n_shards}, "
                  f"~{rate * (n_shards - done[0]) / 60:.0f} min left)", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(work, todo))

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
    for s in range(n_shards):
        os.remove(os.path.join(shard_dir, f"{s:05d}.npy"))
    os.rmdir(shard_dir)
    meta.update(status="complete", dim=dim, completed=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"saved {out_path} [{len(chunks)}, {dim}]")


if __name__ == "__main__":
    main()
