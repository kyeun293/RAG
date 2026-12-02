"""Offline index construction for the Wikipedia KB (output of collect_wiki_v2.py).

    python build_index.py --kb wiki_kb_full --out index/full --stats        # sizes only, no writes
    python build_index.py --kb wiki_kb_full --out index/full --domains Law --max-docs 200 --no-embed
    python build_index.py --kb wiki_kb_full --out index/full                # everything (resumable)

One sub-folder per domain (see config.py). Steps per domain (each is skipped if its output
already exists, unless --rebuild):
    1. tree.json     doc -> heading path -> chunk (no API)
    2. lex.npz       BM25 (no API)
    3. vecs.npy      Solar embeddings of every chunk, in resumable shards (emb/)
    4. graph.json + title_vecs.npy   metadata graph (--kg meta; titles are embedded)
    --reuse-from <index root>   copy vectors of identical chunks from another index (filtered <-> full)
Embedding and graph building use no chat call. Re-running after an interruption continues
from the last finished shard.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
import graph_meta
import lexical
import llm
import wiki_tree


def stats(by_domain, domains):
    print(f"{'domain':12s} {'docs':>8s} {'chars':>14s} {'~chunks':>10s} {'~embed calls':>13s}")
    tot = [0, 0]
    for d in domains:
        recs = by_domain.get(d, [])
        chars = sum(r.get("n_chars", 0) for r in recs)
        chunks = int(chars / (config.CHUNK_TARGET_CHARS * 0.85)) if chars else 0
        print(f"{d:12s} {len(recs):8d} {chars:14,d} {chunks:10,d} {chunks // config.EMBED_BATCH + 1:13,d}")
        tot[0] += chars
        tot[1] += chunks
    dim_note = "x embedding_dim x 2 bytes (float16)"
    print(f"{'total':12s} {'':8s} {tot[0]:14,d} {tot[1]:10,d}   vecs.npy ~ chunks {dim_note}")
    print("(chunk count is an estimate; the real number is printed when tree.json is built)")


def _read(path):
    with open(path) as fh:
        return fh.read()


def embed_parallel(texts, model, batch, workers):
    batches = [texts[i:i + batch] for i in range(0, len(texts), batch)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        parts = list(pool.map(lambda b: llm.embed(b, model, batch_size=len(b)), batches))
    return graph_meta.unit([v for p in parts for v in p])


def _md5(text):
    return hashlib.md5(text.encode()).hexdigest()


def embed_chunks(passages, outdir, args, target="vecs.npy"):
    """Resumable embedding: shards in emb/, then one float16 .npy (row i == passage i)."""
    shard_dir = os.path.join(outdir, "emb")
    os.makedirs(shard_dir, exist_ok=True)
    n, size, t0 = len(passages), args.shard_size, time.time()
    for s in range(0, n, size):
        e = min(n, s + size)
        digest = _md5("\x00".join(passages[s:e]))
        f, m = (os.path.join(shard_dir, f"{s:09d}.{x}") for x in ("npy", "md5"))
        if os.path.exists(f) and os.path.exists(m) and _read(m) == digest:
            continue
        vecs = embed_parallel(passages[s:e], config.EMBED_PASSAGE_MODEL, args.embed_batch, args.workers)
        np.save(f, vecs.astype(config.VEC_DTYPE))
        with open(m, "w") as fh:
            fh.write(digest)
        print(f"  embedded {e}/{n} ({e / n:.0%}), {time.time() - t0:.0f}s", flush=True)
    dim = np.load(os.path.join(shard_dir, f"{0:09d}.npy")).shape[1]    # plain load: no open file handle
    part = os.path.join(outdir, target + ".part")
    out = np.lib.format.open_memmap(part, mode="w+", dtype=config.VEC_DTYPE, shape=(n, dim))
    for s in range(0, n, size):
        out[s:min(n, s + size)] = np.load(os.path.join(shard_dir, f"{s:09d}.npy"))
    out.flush()
    del out                                                           # release the memmap (Windows locks it)
    os.replace(part, os.path.join(outdir, target))                    # never leave a half-written file
    shutil.rmtree(shard_dir, ignore_errors=True)                      # leftovers are harmless
    print(f"  {target}: {n} x {dim}")
    return dim


def _reuse_dirs(args, outdir, domain):
    out = []
    for root in args.reuse_from:
        d = os.path.join(root, domain.lower())
        if (os.path.abspath(d) != os.path.abspath(outdir) and os.path.exists(os.path.join(d, "tree.json"))
                and os.path.exists(os.path.join(d, "vecs.npy"))):
            out.append(d)
    return out


def build_vectors(tree, outdir, args, domain):
    """vecs.npy for this domain. Chunks whose passage text is identical to a chunk of another
    index of the same domain (--reuse-from, e.g. the filtered index when building full) are
    copied; only the rest is sent to the embedding API."""
    passages = [wiki_tree.passage_text(tree, c) for c in tree["chunks"]]
    n, keys = len(passages), [_md5(p) for p in passages]
    srcs, lookup = [], {}
    for d in _reuse_dirs(args, outdir, domain):
        with open(os.path.join(d, "tree.json"), encoding="utf-8") as f:
            st = json.load(f)
        vecs = np.load(os.path.join(d, "vecs.npy"), mmap_mode="r")
        for row, c in enumerate(st["chunks"]):
            lookup.setdefault(_md5(wiki_tree.passage_text(st, c)), (len(srcs), row))
        srcs.append(vecs)
    pick = [lookup.get(k) for k in keys]
    missing = [i for i, x in enumerate(pick) if x is None]
    if srcs:
        print(f"[{domain}] reuse: {n - len(missing)}/{n} chunks copied, {len(missing)} to embed")
    if not srcs or len(missing) == n:
        embed_chunks(passages, outdir, args)
        return
    dim = srcs[0].shape[1]
    if missing:
        embed_chunks([passages[i] for i in missing], outdir, args, target="vecs_missing.npy")
    part = os.path.join(outdir, "vecs.npy.part")
    out = np.lib.format.open_memmap(part, mode="w+", dtype=config.VEC_DTYPE, shape=(n, dim))
    for k, vecs in enumerate(srcs):
        idx = [i for i, x in enumerate(pick) if x is not None and x[0] == k]
        for s in range(0, len(idx), 20000):
            blk = idx[s:s + 20000]
            out[blk] = vecs[[pick[i][1] for i in blk]]
    if missing:
        out[missing] = np.load(os.path.join(outdir, "vecs_missing.npy"))
    out.flush()
    del out, srcs
    os.replace(part, os.path.join(outdir, "vecs.npy"))
    if missing:
        os.remove(os.path.join(outdir, "vecs_missing.npy"))
    print(f"  vecs.npy: {n} x {dim}")


def build_title_vectors(docs, outdir, args, domain):
    """Article-title vectors (graph entity matching); reused by title like the chunk vectors."""
    titles = [d["title"] for d in docs]
    have = {}
    for d in _reuse_dirs(args, outdir, domain):
        gp, tp = os.path.join(d, "graph.json"), os.path.join(d, "title_vecs.npy")
        if os.path.exists(gp) and os.path.exists(tp):
            with open(gp, encoding="utf-8") as f:
                old = json.load(f)["titles"]
            tv = np.load(tp)
            for t, v in zip(old, tv):
                have.setdefault(t, v)
    todo = [t for t in titles if t not in have]
    if todo:
        for t, v in zip(todo, embed_parallel(todo, config.EMBED_PASSAGE_MODEL, 64, args.workers)):
            have[t] = v
    mat = np.stack([have[t] for t in titles]).astype(config.VEC_DTYPE)
    np.save(os.path.join(outdir, "title_vecs.npy"), mat)
    print(f"[{domain}] title_vecs.npy: {mat.shape} ({len(titles) - len(todo)} reused)")


def build_domain(domain, records, args):
    outdir = os.path.join(args.out, domain.lower())
    os.makedirs(outdir, exist_ok=True)
    P = lambda name: os.path.join(outdir, name)  # noqa: E731
    if args.rebuild:
        for name in os.listdir(outdir):
            full = P(name)
            shutil.rmtree(full) if os.path.isdir(full) else os.remove(full)

    # 1. tree
    if os.path.exists(P("tree.json")):
        with open(P("tree.json"), encoding="utf-8") as f:
            tree = json.load(f)
        print(f"[{domain}] tree.json: {len(tree['docs'])} docs, {len(tree['chunks'])} chunks (cached)")
    else:
        tree = wiki_tree.build_domain_tree(args.kb, domain, records, max_docs=args.max_docs)
        with open(P("tree.json"), "w", encoding="utf-8") as f:
            json.dump(tree, f, ensure_ascii=False)
    chunks = tree["chunks"]
    if not chunks:
        print(f"[{domain}] nothing to index")
        return

    # 2. BM25
    if not os.path.exists(P("lex.npz")):
        Xt, vocab = lexical.build([f"{tree['docs'][c['doc']]['title']} {c['h']} {c['t']}" for c in chunks])
        lexical.save(Xt, vocab, outdir)
        print(f"[{domain}] BM25: {Xt.shape[0]} terms x {Xt.shape[1]} chunks, nnz={Xt.nnz}")

    # 3. chunk embeddings
    if not args.no_embed and not os.path.exists(P("vecs.npy")):
        print(f"[{domain}] embedding {len(chunks)} chunks")
        build_vectors(tree, outdir, args, domain)

    # 4. metadata graph
    if args.kg == "meta":
        if not os.path.exists(P("graph.json")):
            g = graph_meta.build_graph(tree["docs"])
            with open(P("graph.json"), "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False)
            print(f"[{domain}] graph: {len(g['titles'])} articles, {len(g['groups'])} hubs")
        if not args.no_embed and not os.path.exists(P("title_vecs.npy")):
            build_title_vectors(tree["docs"], outdir, args, domain)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default=config.KB_DIR, help="collect_wiki_v2.py --out folder")
    ap.add_argument("--out", default=config.INDEX_ROOT)
    ap.add_argument("--domains", nargs="+", default=None)
    ap.add_argument("--max-docs", type=int, default=None, help="debug: first N docs per domain")
    ap.add_argument("--kg", choices=["none", "meta"], default="meta")
    ap.add_argument("--no-embed", action="store_true", help="tree + BM25 (+graph.json) only")
    ap.add_argument("--stats", action="store_true", help="print sizes from the manifest and exit")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--reuse-from", nargs="+", default=[], metavar="INDEX_ROOT",
                    help="existing index root(s) of the same domains (e.g. index/filtered when building "
                         "full): chunks with identical text are copied instead of re-embedded")
    ap.add_argument("--workers", type=int, default=config.EMBED_WORKERS)
    ap.add_argument("--embed-batch", type=int, default=config.EMBED_BATCH)
    ap.add_argument("--shard-size", type=int, default=config.EMBED_SHARD)
    args = ap.parse_args()

    by_domain = wiki_tree.read_manifest(args.kb)
    canon = {d.lower(): d for d in config.DOMAINS}                    # 'law' / 'LAW' -> 'Law'
    merged = {}
    for name, recs in by_domain.items():
        merged.setdefault(canon.get(str(name).strip().lower(), name), []).extend(recs)
    by_domain = merged
    print("manifest domains:", {d: len(v) for d, v in by_domain.items()})
    absent = [d for d in config.DOMAINS if d not in by_domain]
    ignored = [d for d in by_domain if d not in config.DOMAINS]
    if absent:
        print("WARNING: not in this manifest (will be skipped):", absent)
    if ignored:
        print("WARNING: in the manifest but not in config.DOMAINS (ignored):", ignored)
    domains = [d for d in (args.domains or config.DOMAINS) if d in by_domain]
    unknown = [d for d in (args.domains or []) if d not in by_domain]
    if unknown:
        print("not in manifest:", unknown, "| available:", sorted(by_domain))
    if args.stats:
        stats(by_domain, domains)
        return
    for d in domains:
        build_domain(d, by_domain[d], args)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
