"""Term graph for the OpenStax BookIndex (no LLM calls).

OpenStax marks every key term where the textbook defines it:
    <span data-type="term">operant conditioning</span>
That is the textbook counterpart of the entity graph in the Ewha BookRAG (article names):
    entity = key term,  GT-link = term -> the chunk(s) whose page defines it.

    python terms.py            # -> index/terms.json + index/term_vecs.npz (embeddings cached)

At query time `TermGraph.scores()` maps question concepts / option texts to terms
(exact, verbatim n-gram, or embedding match) and returns a graph score per chunk.
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

import config
import llm

P = lambda name: os.path.join(config.INDEX_DIR, name)  # noqa: E731
_TERM = re.compile(r'<span data-type="term"[^>]*>(.*?)</span>', re.S)
_WORD = re.compile(r"[a-z0-9]+")
STOP = set("a an the of and or in on to for by with as at from is are be its".split())


def norm(s):
    """lowercase, drop tags/punctuation and stop words, crude plural stripping."""
    out = []
    for t in _WORD.findall(re.sub(r"<[^>]+>", " ", s).lower()):
        if t in STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return " ".join(out)


def build():
    tree = json.load(open(P("tree.json"), encoding="utf-8"))
    pages = defaultdict(list)                      # section id -> its chunk ids (in order)
    for nid, n in tree.items():
        if n["kind"] == "chunk":
            pages[n["parent"]].append(nid)
    terms, surface = defaultdict(set), {}
    for path in sorted(os.listdir(config.RAW_DIR)):
        book = json.load(open(os.path.join(config.RAW_DIR, path), encoding="utf-8"))
        for pid, html in book["pages"].items():
            sid = f"{book['slug']}:{pid}"
            chunks = sorted(pages.get(sid, []), key=lambda c: int(c.rsplit("#", 1)[1]))
            if not chunks:
                continue
            low = [norm(tree[c]["text"]) for c in chunks]
            for m in _TERM.finditer(html):
                raw = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", m.group(1))).strip()
                key = norm(raw)
                if len(key) < 3 or len(raw) > 80:
                    continue
                # GT-link: the first chunk of the page whose text contains the term
                hit = next((c for c, t in zip(chunks, low) if key in t), chunks[0])
                terms[key].add(hit)
                surface.setdefault(key, raw)
    out = {k: sorted(v) for k, v in terms.items()}
    json.dump({"terms": out, "surface": surface}, open(P("terms.json"), "w", encoding="utf-8"))
    print(f"terms: {len(out)} unique, {sum(map(len, out.values()))} term->chunk links")

    keys = sorted(out)
    cache = {}
    if os.path.exists(P("term_vecs.npz")):
        old = np.load(P("term_vecs.npz"))
        cache = {str(k): v for k, v in zip(old["keys"], old["vecs"])}
    todo = [k for k in keys if k not in cache]
    print(f"term embeddings: {len(keys) - len(todo)} cached, {len(todo)} to embed")
    for s in range(0, len(todo), 512):
        batch = todo[s:s + 512]
        for k, v in zip(batch, llm.embed([surface[k] for k in batch], config.EMBED_PASSAGE_MODEL)):
            cache[k] = np.asarray(v, dtype=np.float32)
        print(f"  {min(s + 512, len(todo))}/{len(todo)}", flush=True)
    np.savez(P("term_vecs.npz"), keys=np.array(keys),
             vecs=np.asarray([cache[k] for k in keys], dtype=np.float32))
    print("term_vecs.npz saved")


class TermGraph:
    def __init__(self, tree):
        d = json.load(open(P("terms.json"), encoding="utf-8"))
        self.terms, self.surface = d["terms"], d["surface"]
        tv = np.load(P("term_vecs.npz"))
        self.keys = [str(k) for k in tv["keys"]]
        v = tv["vecs"].astype(np.float32)
        self.vecs = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
        self.tree = tree
        self.max_len = max(len(k.split()) for k in self.terms)

    def _ngrams(self, text, max_n=5):
        w = norm(text).split()
        return {" ".join(w[i:i + n]) for n in range(1, min(max_n, self.max_len) + 1)
                for i in range(len(w) - n + 1)}

    def match(self, concepts, options, stem, concept_vecs=None):
        """-> {term key: weight}. exact concept 1.0 | embedding >= sim floor (sim) |
        verbatim term in an option 0.8 (single words x0.5) / multi-word term in the stem 0.6."""
        hits = {}

        def put(k, w):
            if k in self.terms and w > hits.get(k, 0.0):
                hits[k] = w
        for c in concepts:
            put(norm(c), 1.0)
        if concept_vecs is not None and len(concept_vecs):
            sims = self.vecs @ concept_vecs.T                    # (T, C)
            for j in range(sims.shape[1]):
                for i in np.argsort(-sims[:, j])[:3]:
                    if sims[i, j] >= config.TERM_MATCH_SIM:
                        put(self.keys[i], float(sims[i, j]))
        for src, w, single in [(" ".join(options), 0.8, True), (stem, 0.6, False)]:
            for g in self._ngrams(src):
                if g in self.terms and (" " in g or single):   # stem: multi-word terms only
                    put(g, w if " " in g else 0.5 * w)
        return hits

    def scores(self, hits, domain=None):
        """term hits -> graph score per chunk id (defining chunk = w, same-page neighbours = 0.5w;
        chunks outside the predicted domain x0.7)."""
        out = {}
        for k, w in hits.items():
            for c in self.terms[k]:
                node = self.tree[c]
                f = 1.0 if (domain is None or node["domain"] == domain) else 0.7
                out[c] = max(out.get(c, 0.0), w * f)
                for nb in self.tree[node["parent"]]["children"]:
                    if nb != c:
                        out[nb] = max(out.get(nb, 0.0), 0.5 * w * f)
        return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
