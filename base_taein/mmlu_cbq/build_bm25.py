"""BM25 over the B1 chunks of both KBs (no API call).

    python build_bm25.py          # -> index/bm25.npz, index/bm25_vocab.json, index/bm25_meta.json

Rows are the B1 chunks in order: textbooks (mmlu_b1/index/textbooks/chunks.jsonl) then wiki,
so row = chunk_id for textbooks and n_textbooks + chunk_id for wiki. One matrix for both KBs,
so document frequencies and lengths are shared and scores are comparable across KBs.
Weights: k1 1.2, b 0.75, idf log(1 + (n - df + 0.5) / (df + 0.5)), stored column-wise so a
query sums the columns of its words. Chunk text only (B1 does not prepend document titles).
Tokenizer: copied from mmlu_bookrag/build_aux.py (`words`), not imported to keep sys.path simple.
"""
import array
import collections
import hashlib
import json
import os
import re
import time

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
B1_INDEX = os.path.join(os.path.dirname(HERE), "mmlu_b1", "index")
OUT_DIR = os.path.join(HERE, "index")
KBS = ("textbooks", "wiki")

_WORD = re.compile(r"[a-z][a-z0-9'-]+")
STOP = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can did do does doing down during each few for from further had has have having
he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
nor not now of off on once only or other our ours ourselves out over own same she should so some such than
that the their theirs them themselves then there these they this those through to too under until up very
was we were what when where which while who whom why will with you your yours yourself yourselves""".split())


def words(text):
    return [w for w in _WORD.findall(text.lower()) if w not in STOP]


def main(k1=1.2, b=0.75):
    os.makedirs(OUT_DIR, exist_ok=True)
    vocab = {}
    rows, cols, vals = array.array("i"), array.array("i"), array.array("f")
    lengths = array.array("f")
    sizes, shas = {}, {}
    start = time.time()
    for kb in KBS:
        path = os.path.join(B1_INDEX, kb, "chunks.jsonl")
        meta = json.load(open(os.path.join(B1_INDEX, kb, "build_meta.json"), encoding="utf-8"))
        shas[kb] = meta["chunks_sha256"]
        n0 = len(lengths)
        with open(path, encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                i = len(lengths)
                assert c["chunk_id"] == i - n0, (kb, c["chunk_id"])
                tf = collections.Counter(words(c["text"]))
                lengths.append(sum(tf.values()))
                for w, n in tf.items():
                    rows.append(i)
                    cols.append(vocab.setdefault(w, len(vocab)))
                    vals.append(n)
        sizes[kb] = len(lengths) - n0
        assert sizes[kb] == meta["n_chunks"], kb
        print(f"{kb}: {sizes[kb]:,} chunks, {len(rows):,} entries so far ({time.time() - start:.0f}s)", flush=True)
    n = len(lengths)
    rows = np.frombuffer(rows, dtype=np.int32)
    cols = np.frombuffer(cols, dtype=np.int32)
    tf = np.frombuffer(vals, dtype=np.float32)
    lengths = np.frombuffer(lengths, dtype=np.float32)
    df = np.bincount(cols, minlength=len(vocab)).astype(np.float32)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    w = idf[cols] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[rows] / lengths.mean()))
    mat = sparse.csc_matrix((w.astype(np.float32), (rows, cols)), shape=(n, len(vocab)))
    sparse.save_npz(os.path.join(OUT_DIR, "bm25.npz"), mat, compressed=False)
    with open(os.path.join(OUT_DIR, "bm25_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f)
    meta = {"built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "k1": k1, "b": b, "kbs": list(KBS),
            "n_chunks": sizes, "row_offset": {"textbooks": 0, "wiki": sizes["textbooks"]},
            "b1_chunks_sha256": shas, "n_words": len(vocab), "nnz": int(mat.nnz),
            "mean_length": float(lengths.mean()),
            "tokenizer_sha256": hashlib.sha256((_WORD.pattern + " ".join(sorted(STOP))).encode()).hexdigest()}
    json.dump(meta, open(os.path.join(OUT_DIR, "bm25_meta.json"), "w"), indent=1)
    print(f"bm25: {n:,} chunks, {len(vocab):,} words, {mat.nnz:,} entries ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
