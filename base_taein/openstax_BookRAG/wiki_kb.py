"""Read-only adapter over a wiki_bookrag domain index (../../wiki_bookrag/index/<kb>/<Domain>/),
exposing the same search()/passage() interface as BookRetriever so verify_pair can use it.

Files are read directly (tree.json, vecs.npy, lex.npz, lex_vocab.json) to avoid module-name
clashes with wiki_bookrag's own config/llm/retrieve modules.
"""
import json
import os
import re

import numpy as np
from scipy import sparse

import config
import llm

# --- copy of wiki_bookrag/lexical.tokenize (must match how lex.npz was built) ---
_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("""a about above after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for from further had has
have having he her here hers him his how i if in into is it its itself just me more most my no nor not of
off on once only or other our out over own same she should so some such than that the their theirs them then
there these they this those through to too under until up very was we were what when where which while who
whom why will with would you your yours""".split())


def tokenize(text):
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in STOP or (len(t) < 2 and not t.isdigit()):
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


def _mm(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class WikiSearch:
    def __init__(self, domain_dir):
        with open(os.path.join(domain_dir, "tree.json"), encoding="utf-8") as f:
            tree = json.load(f)
        self.docs, self.chunks = tree["docs"], tree["chunks"]
        self.vecs = np.asarray(np.load(os.path.join(domain_dir, "vecs.npy")), dtype=np.float32)
        self.Xt = sparse.load_npz(os.path.join(domain_dir, "lex.npz")).tocsr()
        with open(os.path.join(domain_dir, "lex_vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)

    def _lex(self, query):
        ids = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not ids:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return np.asarray(self.Xt[ids].sum(axis=0), dtype=np.float32).ravel()

    def search(self, queries, lex_extra="", k=3):
        qv = np.asarray(llm.embed(queries, config.EMBED_QUERY_MODEL), dtype=np.float32)
        qv /= np.linalg.norm(qv, axis=1, keepdims=True) + 1e-9
        dense = (self.vecs @ qv.T).max(1)
        lex = self._lex(" ".join(queries) + " " + lex_extra)
        text = 0.75 * _mm(dense) + 0.25 * _mm(lex)
        return [int(i) for i in np.argsort(-text)[:k]]

    def passage(self, n):
        ch = self.chunks[n]
        return f"Wikipedia > {self.docs[ch['doc']]['title']} > {ch['h']}", ch["t"]


class MixedSearch:
    """Verify-step search over both KBs: top-k_wiki Wikipedia chunks + top-k_book OpenStax chunks."""

    def __init__(self, wiki, book, k_wiki=2, k_book=2):
        self.wiki, self.book, self.kw, self.kb = wiki, book, k_wiki, k_book

    def search(self, queries, lex_extra="", k=3):
        return ([("w", i) for i in self.wiki.search(queries, lex_extra, self.kw)]
                + [("b", n) for n in self.book.search(queries, lex_extra, self.kb)])

    def passage(self, n):
        src, nid = n
        return (self.wiki if src == "w" else self.book).passage(nid)
