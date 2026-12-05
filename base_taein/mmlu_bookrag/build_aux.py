"""Step 3 (no API call): lexical index and entity links for index/<kb>/.

    python build_aux.py --kb textbooks
    python build_aux.py --kb wiki

bm25.npz / bm25_vocab.json
    BM25 weights (k1 1.2, b 0.75) of every chunk's breadcrumb + text, stored column-wise so a
    query sums the columns of its words. Words: lowercase [a-z][a-z0-9'-]+, English stop words out.
entities.json  {"links": {entity key: [chunk_id, ...]}, "surface": {key: text}}
    The entity graph of BookRAG, built without an LLM from structure the sources already mark:
    - OpenStax: every <span data-type="term"> (the book's key terms). A term links to the first
      chunk of its book that contains it and to the book's glossary ("Key Terms") chunk with it.
    - Wikipedia: the article title (without a "(...)" qualifier) links to the article's first chunk.
    - Other textbooks (PDF / Manifold / Quarto / XHTML): no entity markup; not linked.
    Keys are normalized with `norm_terms` (lowercase words, stop words out, simple plural strip).
"""
import argparse
import array
import collections
import glob
import json
import os
import re

import numpy as np
from scipy import sparse

import bookrag_config as cfg

_WORD = re.compile(r"[a-z][a-z0-9'-]+")
STOP = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours ourselves out over own same she should so some such than
that the their theirs them themselves then there these they this those through to too under until up very
was we were what when where which while who whom why will with you your yours yourself yourselves""".split())


def words(text):
    return [w for w in _WORD.findall(text.lower()) if w not in STOP]


def norm_terms(text):
    out = []
    for w in words(re.sub(r"<[^>]+>", " ", text)):
        w = w.strip("'-")
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w:
            out.append(w)
    return " ".join(out)


def load_chunks(index_dir):
    docs = {}
    with open(os.path.join(index_dir, "docs.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs[d["doc_id"]] = d
    chunks = []
    with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return docs, chunks


def build_bm25(docs, chunks, index_dir, k1=1.2, b=0.75):
    vocab = {}
    rows, cols, vals = array.array("i"), array.array("i"), array.array("f")   # compact (wiki: ~10^8)
    lengths = np.zeros(len(chunks), dtype=np.float32)
    for i, c in enumerate(chunks):
        title = " ".join([docs[c["doc_id"]]["doc_title"]] + c["path"])
        tf = collections.Counter(words(title + "\n" + c["text"]))
        lengths[i] = sum(tf.values())
        for w, n in tf.items():
            rows.append(i)
            cols.append(vocab.setdefault(w, len(vocab)))
            vals.append(n)
    rows, cols = np.frombuffer(rows, dtype=np.int32), np.frombuffer(cols, dtype=np.int32)
    tf = np.frombuffer(vals, dtype=np.float32)
    n = len(chunks)
    df = np.bincount(cols, minlength=len(vocab)).astype(np.float32)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    w = idf[cols] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[rows] / lengths.mean()))
    mat = sparse.csc_matrix((w.astype(np.float32), (rows, cols)), shape=(n, len(vocab)))
    sparse.save_npz(os.path.join(index_dir, "bm25.npz"), mat)
    with open(os.path.join(index_dir, "bm25_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f)
    print(f"bm25: {n:,} chunks, {len(vocab):,} words, {mat.nnz:,} entries")


_TERM = re.compile(r'<span data-type="term"[^>]*>(.*?)</span>', re.S)


def openstax_entities(docs, chunks, openstax_dir):
    manifest = json.load(open(os.path.join(openstax_dir, "openstax-manifest.json"), encoding="utf-8"))
    by_doc = collections.defaultdict(list)
    for c in chunks:
        by_doc[c["doc_id"]].append(c)
    links, surface = collections.defaultdict(set), {}
    for book in manifest["books"]:
        doc_id = f"openstax:{book['slug']}"
        data = json.load(open(os.path.join(openstax_dir, "openstax-" + book["file"]), encoding="utf-8"))
        terms = {}
        for html in data["pages"].values():
            for m in _TERM.finditer(html):
                raw = " ".join(re.sub(r"<[^>]+>", " ", m.group(1)).split())
                key = norm_terms(raw)
                if len(key) >= 3 and len(raw) <= 80:
                    terms.setdefault(key, raw)
        normed = [(c["chunk_id"], " " + norm_terms(c["text"]) + " ",
                   any(p.lower() in ("key terms", "glossary") for p in c["path"])) for c in by_doc[doc_id]]
        for key, raw in terms.items():
            pad = f" {key} "
            first = next((cid for cid, t, _ in normed if pad in t), None)
            gloss = next((cid for cid, t, g in normed if g and pad in t), None)
            for cid in (first, gloss):
                if cid is not None:
                    links[key].add(cid)
            if first is not None or gloss is not None:
                surface.setdefault(key, raw)
    return links, surface


def wiki_entities(docs, chunks):
    links, surface, seen = collections.defaultdict(set), {}, set()
    for c in chunks:                       # chunks are in document order: first chunk per doc
        if c["doc_id"] in seen:
            continue
        seen.add(c["doc_id"])
        title = re.sub(r"\s*\([^)]*\)\s*$", "", docs[c["doc_id"]]["doc_title"])
        key = norm_terms(title)
        if len(key) >= 3:
            links[key].add(c["chunk_id"])
            surface.setdefault(key, title)
    return links, surface


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", choices=cfg.KBS, required=True)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--openstax-dir", default=cfg.b1.OPENSTAX_DIR)
    args = ap.parse_args()
    index_dir = args.index_dir or os.path.join(cfg.INDEX_DIR, args.kb)
    docs, chunks = load_chunks(index_dir)
    assert [c["chunk_id"] for c in chunks] == list(range(len(chunks)))
    build_bm25(docs, chunks, index_dir)
    if args.kb == "textbooks":
        links, surface = openstax_entities(docs, chunks, args.openstax_dir)
    else:
        links, surface = wiki_entities(docs, chunks)
    out = {"links": {k: sorted(v) for k, v in links.items()}, "surface": surface}
    with open(os.path.join(index_dir, "entities.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    n_links = sum(map(len, out["links"].values()))
    print(f"entities: {len(out['links']):,} keys, {n_links:,} entity->chunk links")


if __name__ == "__main__":
    main()
