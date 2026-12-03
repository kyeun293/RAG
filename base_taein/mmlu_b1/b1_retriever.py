"""Dense top-k retrieval over one or both B1 indexes (textbooks, wiki).

Same scoring as base_taein NaiveRetriever: the whole question prompt (with options) is
embedded with solar-embedding-2-query, and chunks are ranked by cosine similarity
(vectors are L2-normalized, so cosine == dot product). With two indexes, the global
top-k is taken over both (both use the same embedding model).
"""
import json
import os

import numpy as np

import config
from build_index import embed_batch, normalize


class Index:
    def __init__(self, kb, index_dir=None):
        self.kb = kb
        self.dir = index_dir or os.path.join(config.INDEX_DIR, kb)
        self.meta = json.load(open(os.path.join(self.dir, "build_meta.json"), encoding="utf-8"))
        if self.meta.get("status") != "complete":
            raise SystemExit(f"index {self.dir} is not complete (run build_index.py --kb {kb})")
        self.vectors = np.load(os.path.join(self.dir, "vectors.npy"), mmap_mode="r")
        self.chunks = []
        with open(os.path.join(self.dir, "chunks.jsonl"), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                self.chunks.append((c["doc_id"], c["char_start"], c["text"]))
        assert len(self.chunks) == self.vectors.shape[0] == self.meta["n_chunks"], self.dir

    def top(self, q, k):
        scores = np.asarray(self.vectors @ q)
        if k >= len(scores):
            idx = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, k)[:k]
            idx = part[np.argsort(-scores[part])]
        return [(float(scores[i]), self.kb, int(i)) for i in idx]


class B1Retriever:
    def __init__(self, kbs, index_dirs=None):
        index_dirs = index_dirs or {}
        self.indexes = {kb: Index(kb, index_dirs.get(kb)) for kb in kbs}
        dims = {ix.vectors.shape[1] for ix in self.indexes.values()}
        models = {ix.meta["embed_model"] for ix in self.indexes.values()}
        assert len(dims) == 1 and models == {config.EMBED_PASSAGE_MODEL}, (dims, models)

    def search(self, query, k=config.TOP_K):
        """Global top-k: [{"kb", "chunk_id", "doc_id", "char_start", "score", "text"}]."""
        q = normalize(embed_batch([query], config.EMBED_QUERY_MODEL))[0]
        hits = []
        for ix in self.indexes.values():
            hits.extend(ix.top(q, k))
        hits.sort(key=lambda h: -h[0])
        out = []
        for score, kb, i in hits[:k]:
            doc_id, start, text = self.indexes[kb].chunks[i]
            out.append({"kb": kb, "chunk_id": i, "doc_id": doc_id, "char_start": start,
                        "score": round(score, 4), "text": text})
        return out
