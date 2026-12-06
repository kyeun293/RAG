"""BookRAG query-time retrieval over the tree indexes (textbooks, wiki, or both).

Operators (BookRAG paper -> here); ideas borrowed from yeeun openstax_BookRAG (d5a7244) are marked [y]:
  Formulator   1 LLM call (reasoning none, T=0): domain, key concepts, up to 3 search queries [y]
  Selector     soft domain filter: +DOMAIN_BOOST for chunks of the predicted domain [y]
  Reasoner
    text       dense (question prompt + Formulator queries) and BM25, min-max mixed [y]
    tree       leaf-section score = best chunk + 0.3 x mean of its top-3 chunks in the top 400 [y];
               all chunks of the best SECTION_POOL sections become candidates
    graph      entities (OpenStax key terms, Wikipedia titles) matched in concepts / options /
               stem -> linked chunks (and their section neighbours at half weight)
  Skyline      Pareto frontier over (structure score, text score), then filled by combined score
               up to MAX_CHUNKS / MAX_CHARS [y]. Structure score = max(graph, section support),
               where section support is the section score from the OTHER chunks of the chunk's
               section (v2, 12/06). In v1 (commit a2cffa7) it used the chunk's own score as well, so
               the best text chunk always dominated and the skyline had one point (dev: 91% / 83%).

No LLM call except the Formulator. Vectors are memory-mapped.
"""
import json
import os
import random
import re
import time

import numpy as np
from scipy import sparse

import bookrag_config as cfg
from build_aux import norm_terms, words
from build_index import embed_batch, normalize          # mmlu_b1/build_index.py
from build_tree_index import breadcrumb

DOMAINS = ("law", "psychology", "business", "philosophy", "history")

FORMULATOR_SYSTEM = """You plan retrieval from a library of college textbooks and encyclopedia articles (law, psychology, business/economics/accounting/finance, philosophy, history). Do NOT answer the question. Output JSON only:
{"domain": one of "law" | "psychology" | "business" | "philosophy" | "history",
 "concepts": [up to 6 key terms, theories, people, cases or events an index would list],
 "queries": [up to 3 short search queries for the passages needed to decide between the options]}"""


def split_question(prompt):
    """(stem, [option texts]) from 'QUESTION n) ...\\n(A) ...'."""
    body = re.sub(r"^\s*QUESTION\s*\d+\)\s*", "", prompt)
    parts = re.split(r"(?:^|[\n ])[ \t]*\(([A-J])\)\s*", body)
    return parts[0].strip(), [parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)]


def _mm(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def skyline(cands):
    """Keep candidates no other candidate beats on both scores."""
    keep, best = [], -1.0
    for cid, (_, t) in sorted(cands.items(), key=lambda kv: (-kv[1][0], -kv[1][1])):
        if t > best:
            keep.append(cid)
            best = t
    return keep


def chat_json(messages, max_tokens=512, max_attempts=6):
    """One Formulator call (retried only on rate-limit / connection / 5xx errors, which are not
    new LLM invocations). Returns (raw text, api attempts)."""
    from build_index import _RETRY
    for attempt in range(max_attempts):
        try:
            r = cfg.b1.base_llm.get_client().chat.completions.create(
                model=cfg.b1.CHAT_MODEL, messages=messages, temperature=0, max_tokens=max_tokens,
                reasoning_effort="none", response_format={"type": "json_object"})
            return r.choices[0].message.content or "", attempt + 1
        except _RETRY:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)


def parse_plan(raw):
    text = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M).strip()
    try:
        plan = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            plan = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            plan = {}
    if not isinstance(plan, dict):
        plan = {}
    as_list = lambda v: v if isinstance(v, list) else []  # noqa: E731
    return {"domain": plan.get("domain") if plan.get("domain") in DOMAINS else None,
            "concepts": [str(c).strip() for c in as_list(plan.get("concepts")) if str(c).strip()][:6],
            "queries": [str(q).strip() for q in as_list(plan.get("queries")) if str(q).strip()][:3],
            "parsed": bool(plan)}


class TreeIndex:
    def __init__(self, kb, index_dir=None):
        self.kb = kb
        d = index_dir or os.path.join(cfg.INDEX_DIR, kb)
        meta = json.load(open(os.path.join(d, "build_meta.json"), encoding="utf-8"))
        if meta.get("status") != "complete":
            raise SystemExit(f"index {d} is not complete")
        self.vectors = np.load(os.path.join(d, "vectors.npy"), mmap_mode="r")
        self.docs = {}
        with open(os.path.join(d, "docs.jsonl"), encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                self.docs[doc["doc_id"]] = doc
        self.chunks = []
        with open(os.path.join(d, "chunks.jsonl"), encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))
        assert len(self.chunks) == self.vectors.shape[0] == meta["n_chunks"], d
        self.sec = np.array([c["sec"] for c in self.chunks], dtype=np.int64)
        self.sec_chunks = {}
        for i, c in enumerate(self.chunks):
            self.sec_chunks.setdefault(c["sec"], []).append(i)
        doms = []
        for c in self.chunks:
            doc = self.docs[c["doc_id"]]
            doms.append(set(doc["domains"]) if "domains" in doc else {doc["domain"]})
        self.domain_mask = {dm: np.array([dm in s for s in doms]) for dm in DOMAINS}
        self.bm25 = sparse.load_npz(os.path.join(d, "bm25.npz")).tocsc()
        self.vocab = json.load(open(os.path.join(d, "bm25_vocab.json"), encoding="utf-8"))
        ent = json.load(open(os.path.join(d, "entities.json"), encoding="utf-8"))
        self.links, self.surface = ent["links"], ent["surface"]
        self.max_ent_words = max((len(k.split()) for k in self.links), default=1)
        self.meta = meta

    def lexical(self, query_words):
        cols = sorted({self.vocab[w] for w in query_words if w in self.vocab})
        if not cols:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return np.asarray(self.bm25[:, cols].sum(axis=1)).ravel()

    def entity_hits(self, concepts, options, stem):
        """{entity key: weight}: concept exactly 1.0; multi-word entity inside an option 0.8;
        multi-word entity inside the stem 0.6. (v1 also took one-word entities in options at 0.4:
        mostly generic titles such as "Gold", "Recall"; dropped in v2.)"""
        hits = {}

        def put(k, w):
            if k in self.links and w > hits.get(k, 0.0):
                hits[k] = w
        for c in concepts:
            put(norm_terms(c), 1.0)
        for src, w in [(" ".join(options), 0.8), (stem, 0.6)]:
            toks = norm_terms(src).split()
            for n in range(2, min(5, self.max_ent_words) + 1):
                for i in range(len(toks) - n + 1):
                    put(" ".join(toks[i:i + n]), w)
        return hits

    def graph_scores(self, hits, domain):
        out = {}
        for k, w in hits.items():
            for cid in self.links[k]:
                f = 1.0 if domain is None or self.domain_mask[domain][cid] else 0.7
                out[cid] = max(out.get(cid, 0.0), w * f)
                for nb in self.sec_chunks[self.chunks[cid]["sec"]]:
                    if nb != cid:
                        out[nb] = max(out.get(nb, 0.0), 0.5 * w * f)
        return out


class BookRetriever:
    def __init__(self, kbs, index_dirs=None):
        index_dirs = index_dirs or {}
        self.indexes = [TreeIndex(kb, index_dirs.get(kb)) for kb in kbs]
        assert len({ix.vectors.shape[1] for ix in self.indexes}) == 1

    def formulate(self, prompt):
        raw, attempts = chat_json([{"role": "system", "content": FORMULATOR_SYSTEM},
                                   {"role": "user", "content": prompt[:6000]}])
        return parse_plan(raw), raw, attempts

    def retrieve(self, prompt, plan):
        p = cfg
        stem, options = split_question(prompt)
        queries = [prompt] + plan["queries"] + ([", ".join(plan["concepts"])] if plan["concepts"] else [])
        q = normalize(embed_batch(queries, cfg.b1.EMBED_QUERY_MODEL))           # (Q, dim)
        lex_words = words(" ".join([stem] + options + plan["concepts"] + plan["queries"]))

        # Text reasoning over all chunks of all indexes (one global scale)
        dense, lex, owner = [], [], []
        for j, ix in enumerate(self.indexes):
            sims = np.asarray(ix.vectors @ q.T)                               # (N, Q)
            dense.append(0.5 * sims[:, 0] + 0.5 * sims.max(axis=1))
            lex.append(ix.lexical(lex_words))
            owner.append(np.full(len(ix.chunks), j, dtype=np.int32))
        dense, lex, owner = np.concatenate(dense), np.concatenate(lex), np.concatenate(owner)
        offsets = np.cumsum([0] + [len(ix.chunks) for ix in self.indexes])
        text = p.TEXT_DENSE_WEIGHT * _mm(dense) + (1 - p.TEXT_DENSE_WEIGHT) * _mm(lex)
        if plan["domain"]:
            text = text + p.DOMAIN_BOOST * np.concatenate([ix.domain_mask[plan["domain"]]
                                                           for ix in self.indexes])

        def loc(g):                                   # global row -> (index, local row)
            j = int(owner[g])
            return self.indexes[j], int(g - offsets[j])

        # Tree reasoning: leaf-section scores from the top TREE_TOP chunks
        top = np.argpartition(-text, p.TREE_TOP)[:p.TREE_TOP]
        sec_vals = {}
        for g in top:
            ix, i = loc(g)
            sec_vals.setdefault((int(owner[g]), int(ix.sec[i])), []).append(float(text[g]))
        sec_fn = lambda v: max(v) + 0.3 * float(np.mean(sorted(v, reverse=True)[:3])) if v else 0.0  # noqa: E731
        sec_score = {s: sec_fn(v) for s, v in sec_vals.items()}
        hi = max(sec_score.values())
        top_secs = sorted(sec_score, key=sec_score.get, reverse=True)[:p.SECTION_POOL]

        pool = {int(g) for g in np.argsort(-text)[:p.DENSE_POOL]}
        for j, s in top_secs:
            pool |= {int(offsets[j]) + i for i in self.indexes[j].sec_chunks[s]}

        # Graph reasoning: entity links
        graph, ent_trace = {}, {}
        for j, ix in enumerate(self.indexes):
            hits = ix.entity_hits(plan["concepts"], options, stem)
            for cid, w in ix.graph_scores(hits, plan["domain"]).items():
                graph[int(offsets[j]) + cid] = w
            ent_trace.update({f"{ix.kb}:{ix.surface.get(k, k)}": round(w, 2)
                              for k, w in sorted(hits.items(), key=lambda kv: -kv[1])[:6]})
        pool |= set(sorted(graph, key=graph.get, reverse=True)[:p.GRAPH_POOL])

        def structure(g):                             # support from the section's other chunks, or graph
            ix, i = loc(g)
            vals = list(sec_vals.get((int(owner[g]), int(ix.sec[i])), []))
            if g in top_set:
                vals.remove(float(text[g]))
            return max(sec_fn(vals) / hi, graph.get(g, 0.0))
        top_set = {int(g) for g in top}
        cands = {g: (structure(g), float(text[g])) for g in pool}

        # Skyline, then fill by combined score
        rank = lambda g: p.STRUCTURE_WEIGHT * cands[g][0] + cands[g][1]  # noqa: E731
        sky = skyline(cands)
        order = sorted(sky, key=rank, reverse=True)[:p.MAX_CHUNKS]
        order += [g for g in sorted(cands, key=rank, reverse=True) if g not in order]
        out, size = [], 0
        for g in order:
            if len(out) >= p.MAX_CHUNKS:
                break
            ix, i = loc(g)
            c = ix.chunks[i]
            if out and size + len(c["text"]) > p.MAX_CHARS:
                continue
            size += len(c["text"])
            out.append({"kb": ix.kb, "chunk_id": i, "doc_id": c["doc_id"], "char_start": None,
                        "sec": c["sec"], "part": c["part"], "score": round(rank(g), 4),
                        "tree": round(cands[g][0], 4), "text_score": round(cands[g][1], 4),
                        "graph": round(graph.get(g, 0.0), 3), "on_skyline": g in sky,
                        "text": breadcrumb(ix.docs[c["doc_id"]]["doc_title"], c["path"]) + "\n" + c["text"]})
        trace = {"skyline": len(sky), "pool": len(pool), "entities": ent_trace,
                 "n_queries": len(queries)}
        return out, trace
