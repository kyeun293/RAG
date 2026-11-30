"""Metadata knowledge graph (kg = meta): no LLM calls, built from the KB manifest.

  entities : one per article (name = title) + one hub per outline section / category label
  edges    : article <-> hub for every label the article was collected under
             (collect_wiki_v2.py records them in manifest "sources"); a hub's edge weight
             is damped by its size, so huge sections do not flood the graph
  GT-link  : article entity -> all chunks of that article
  query    : the formulator's entities are matched to article titles (exact title or
             embedding cosine), personalized PageRank spreads the score over the hubs to
             sibling articles, and every chunk inherits its article's score.
"""
import math
import re

import numpy as np
from scipy import sparse

import config


def _key(name):
    """Normalised title key: lower-case, no '(disambiguation)' suffix, single spaces."""
    name = re.sub(r"\s*\([^)]*\)\s*$", "", str(name))
    return " ".join(name.lower().split())


def unit(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)


def build_graph(docs):
    """-> graph dict {"titles": [...], "groups": [{"label", "docs": [doc idx]}]}"""
    groups = {}
    for i, d in enumerate(docs):
        labels = set()
        for lab in d.get("sources", []):
            if not lab or lab == "seed":
                continue
            labels.add(lab)
            if " > " in lab:                      # list-derived label -> also its parent section
                labels.add(lab.split(" > ", 1)[0])
        for lab in labels:
            groups.setdefault(lab, []).append(i)
    return {"titles": [d["title"] for d in docs],
            "groups": [{"label": lab, "docs": ds} for lab, ds in groups.items() if len(ds) >= 2]}


class MetaGraph:
    def __init__(self, graph, title_vecs):
        self.titles = graph["titles"]
        D, G = len(self.titles), len(graph["groups"])
        self.D = D
        rows, cols, w = [], [], []
        for gi, g in enumerate(graph["groups"]):
            wt = 1.0 / math.log(2 + len(g["docs"]))
            for d in g["docs"]:
                rows += [d, D + gi]
                cols += [D + gi, d]
                w += [wt, wt]
        A = sparse.csr_matrix((w, (rows, cols)), shape=(D + G, D + G), dtype=np.float32)
        deg = np.asarray(A.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        self.PT = (sparse.diags(inv) @ A).T.tocsr()          # column-stochastic transition
        self.vecs = (np.asarray(title_vecs, dtype=np.float32)
                     if title_vecs is not None and len(title_vecs) else None)
        self.by_key = {}
        for i, t in enumerate(self.titles):
            self.by_key.setdefault(_key(t), []).append(i)

    def match(self, names, name_vecs, min_sim=config.ENTITY_MATCH_SIM,
              topk=config.ENTITY_MATCH_TOPK):
        """Query entity strings -> {article idx: weight}."""
        hits = {}
        for name in names:
            for i in self.by_key.get(_key(name), []):
                hits[i] = 1.0
        if self.vecs is not None and len(name_vecs):
            sims = self.vecs @ np.asarray(name_vecs, dtype=np.float32).T      # (D, #entities)
            for j in range(sims.shape[1]):
                col = sims[:, j]
                for i in np.argsort(-col)[:topk]:
                    if col[i] >= min_sim:
                        hits[int(i)] = max(hits.get(int(i), 0.0), float(col[i]))
        return hits

    def ppr(self, seeds, alpha=config.PPR_ALPHA, iters=config.PPR_ITERS):
        """Personalized PageRank; returns the score of every article (length D)."""
        n = self.PT.shape[0]
        if not seeds:
            return np.zeros(self.D, dtype=np.float32)
        p = np.zeros(n, dtype=np.float32)
        for i, w in seeds.items():
            p[i] = w
        p /= p.sum()
        r = p.copy()
        for _ in range(iters):
            r = alpha * (self.PT @ r) + (1 - alpha) * p
        return r[:self.D]
