"""Sparse BM25 over chunks (English word tokens), stored term-major so a query is a
sum of a few sparse rows. Pure numpy/scipy; no Python loop over documents at query time.
"""
import json
import os
import re
from array import array

import numpy as np
from scipy import sparse

import config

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
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):   # crude plural stripping
            t = t[:-1]
        out.append(t)
    return out


def build(texts, k1=config.BM25_K1, b=config.BM25_B):
    """-> (Xt: csr (V x N) of BM25 weights, vocab: {term: id})"""
    vocab, indptr, indices, tfs = {}, array("q", [0]), array("i"), array("f")
    for text in texts:
        counts = {}
        for tok in tokenize(text):
            counts[tok] = counts.get(tok, 0) + 1
        for tok, c in counts.items():
            indices.append(vocab.setdefault(tok, len(vocab)))
            tfs.append(c)
        indptr.append(len(indices))
    n, v = len(texts), len(vocab)
    indptr = np.frombuffer(indptr, dtype=np.int64)
    indices = np.frombuffer(indices, dtype=np.int32)
    tf = np.frombuffer(tfs, dtype=np.float32)
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    length = np.bincount(rows, weights=tf, minlength=n).astype(np.float32)
    df = np.bincount(indices, minlength=v).astype(np.float32)
    idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    avg = max(float(length.mean()) if n else 1.0, 1e-6)
    w = idf[indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length[rows] / avg))
    X = sparse.csr_matrix((w.astype(np.float32), indices, indptr), shape=(n, v))
    return X.T.tocsr(), vocab


def save(Xt, vocab, directory):
    sparse.save_npz(os.path.join(directory, "lex.npz"), Xt)
    with open(os.path.join(directory, "lex_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)


class LexIndex:
    def __init__(self, Xt, vocab):
        self.Xt, self.vocab, self.n = Xt, vocab, Xt.shape[1]

    @classmethod
    def load(cls, directory):
        Xt = sparse.load_npz(os.path.join(directory, "lex.npz")).tocsr()
        with open(os.path.join(directory, "lex_vocab.json"), encoding="utf-8") as f:
            return cls(Xt, json.load(f))

    def scores(self, query):
        ids = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not ids:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.Xt[ids].sum(axis=0), dtype=np.float32).ravel()
