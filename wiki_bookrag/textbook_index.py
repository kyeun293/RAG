"""Textbook KB (OpenStax 24 + external 21 books) from the team's prebuilt index
(wiseji branch, base_taein/mmlu_bookrag, Drive kb/mmlu_bookrag_v2_preprocessed/index/textbooks).

Files read from config.TEXTBOOK_INDEX_DIR (no API call, nothing rebuilt):
    chunks.jsonl   {chunk_id, doc_id, sec, path, part, text}   (chunk_id = row of vectors.npy / bm25.npz)
    docs.jsonl     {doc_id, doc_title, domain}
    vectors.npy    float32 [chunks, 1024], solar-embedding-2-passage, L2-normalised
    bm25.npz       sparse [chunks, words] BM25 weights, bm25_vocab.json {word: column}

TextbookDomain mimics retrieve.DomainIndex (docs/chunks/chunk_doc/dense/lex/graph) so the
existing retrieve() loop can search it like one more domain.
Exercise / question / answer sections are dropped (rule: no Q-A pairs as retrieval sources).
"""
import json
import os
import re
import threading

import numpy as np
from scipy import sparse

import config

DROP_SECTION = re.compile(
    r"review questions|critical thinking (questions|exercises)|^questions$|problem set|exercise set|^problems?$|"
    r"check your understanding|assessment questions|personal application questions|self-check|"
    r"decision exercises|application exercises|exercise solutions|answer key|^answers?\b|solutions? to|"
    r"case questions|discussion questions|essay questions|reflection questions|test prep|"
    r"multiple choice|true or false|short answer|end-of-chapter|chapter review questions", re.I)
_TOK = re.compile(r"[a-z0-9]+")


class _Lex:
    def __init__(self, Xt, vocab):
        self.Xt, self.vocab, self.n = Xt, vocab, Xt.shape[1]

    def scores(self, query):
        ids = set()
        for t in _TOK.findall(query.lower()):
            for v in (t, t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else None):
                if v and v in self.vocab:
                    ids.add(self.vocab[v])
        if not ids:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.Xt[sorted(ids)].sum(axis=0), dtype=np.float32).ravel()


class TextbookDomain:
    graph = None

    def __init__(self, domain, docs, chunks, rows, vecs, Xt_all, vocab):
        self.domain = domain
        self.docs = docs                                  # [{"title", "doc_id"}]
        self.chunks = chunks                              # [{"id", "h", "t"}]
        self.chunk_doc = np.array([c["_doc"] for c in chunks], dtype=np.int32)
        self.vecs = np.ascontiguousarray(vecs[rows], dtype=np.float16)
        self.lex = _Lex(Xt_all[rows].T.tocsr(), vocab)

    def dense(self, Q, block=50000):
        out = np.empty(len(self.vecs), dtype=np.float32)
        for s in range(0, len(out), block):
            out[s:s + block] = (np.asarray(self.vecs[s:s + block], dtype=np.float32) @ Q.T).max(axis=1)
        return out


_CACHE, _LOCK = {}, threading.Lock()


def load(root=None):
    """-> {Domain: TextbookDomain}; loaded once per process."""
    root = root or config.TEXTBOOK_INDEX_DIR
    with _LOCK:
        if root in _CACHE:
            return _CACHE[root]
        P = lambda n: os.path.join(root, n)  # noqa: E731
        docs = {}
        with open(P("docs.jsonl"), encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                docs[d["doc_id"]] = d
        by_dom = {}                                       # Domain -> (rows, chunks, doc list, doc pos)
        dropped = 0
        with open(P("chunks.jsonl"), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                path = c.get("path") or []
                if any(DROP_SECTION.search(p or "") for p in path[-2:]):
                    dropped += 1
                    continue
                meta = docs[c["doc_id"]]
                dom = meta["domain"].capitalize()
                if dom not in config.DOMAINS:
                    continue
                rows, chunks, dlist, dpos = by_dom.setdefault(dom, ([], [], [], {}))
                if c["doc_id"] not in dpos:
                    dpos[c["doc_id"]] = len(dlist)
                    dlist.append({"title": meta["doc_title"], "doc_id": c["doc_id"]})
                text = c["text"]
                head = " > ".join(p for p in path[1:] if p) if len(path) > 1 else (path[0] if path else "")
                rows.append(c["chunk_id"])
                chunks.append({"id": f"tb{c['chunk_id']}", "h": head, "t": text,
                               "_doc": dpos[c["doc_id"]]})
        vecs = np.load(P("vectors.npy"), mmap_mode="r")
        Xt_all = sparse.load_npz(P("bm25.npz")).tocsr()            # [chunks, words]
        with open(P("bm25_vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        out = {}
        for dom, (rows, chunks, dlist, _) in by_dom.items():
            rows = np.asarray(rows, dtype=np.int64)
            out[dom] = TextbookDomain(dom, dlist, chunks, rows, vecs, Xt_all, vocab)
        out["_dropped"] = dropped
        _CACHE[root] = out
        return out
