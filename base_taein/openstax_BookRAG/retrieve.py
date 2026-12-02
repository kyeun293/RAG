"""BookRAG-style query-time retrieval over the OpenStax BookIndex.

Operators (paper -> here):
  Formulator  Extract/Decompose   1 Solar call: domain + key concepts + search queries
  Selector    Filter_Range        domain -> boost books of that domain (soft filter)
  Reasoner    Text_Reasoning      dense (Solar embedding, option-aware) + word BM25
              Tree_Reasoning      section score = aggregate of its chunks' scores
                                  (tree T stands in for the entity graph G)
              Skyline_Ranker      Pareto frontier over (section score, chunk score)
  Synthesizer Answer              1 Solar call with the selected chunks

Per question: 2 Solar calls (1 with --no-formulator, 1 with --mode llm), always <= 5.
"""
import json
import os
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

import config
import llm
from tree import path_of

FORMULATOR_SYSTEM = """You plan retrieval from a library of college textbooks (psychology, philosophy, law and government, business/economics/accounting/finance, history). Do NOT answer the question. Output JSON only:
{"domain": one of "law" | "psychology" | "business" | "philosophy" | "history",
 "concepts": [up to 6 key terms, theories, people, cases or events a textbook index would list],
 "queries": [up to 3 short search queries for the textbook passages needed to decide between the options],
 "qtype": "calculation" if answering mainly requires numeric computation (finance, accounting, statistics, economics formulas), otherwise "concept"}"""

ANSWER_SYSTEM = """You are an expert answering a multiple-choice exam question.
Retrieved textbook passages are given as background; they may be incomplete or only partly relevant. Use them when they apply, otherwise rely on your own expert knowledge.
- For calculations, write out each step.
- Compare the options carefully and eliminate wrong ones.
- Exactly one option is correct. Never answer "none" or "cannot be determined": if the passages do not settle it, pick the most plausible option from your own knowledge.
Reason concisely, then finish with exactly one final line: [ANSWER]: (X)"""

CALC_SYSTEM = """You are an expert solving a quantitative multiple-choice exam question.
- Identify the formula or method, define each variable from the question, then compute step by step, keeping units and enough decimal places.
- Re-check the arithmetic once, then match the result to the closest option.
- Exactly one option is correct.
Finish with exactly one final line: [ANSWER]: (X)"""

LLM_ONLY_SYSTEM = """You are an expert answering a multiple-choice exam question.
- For calculations, write out each step.
- Compare the options carefully and eliminate wrong ones.
Reason concisely, then finish with exactly one final line: [ANSWER]: (X)"""


def split_question(prompt):
    """(stem, [option texts]) from 'QUESTIONn) ...\\n(A) ...'."""
    body = re.sub(r"^\s*QUESTION\s*\d+\)\s*", "", prompt)
    parts = re.split(r"(?:^|[\n ])[ \t]*\(([A-J])\)\s*", body)
    stem, opts = parts[0].strip(), []
    for i in range(1, len(parts) - 1, 2):
        opts.append(parts[i + 1].strip())
    return stem, opts


class BM25:
    """Word BM25 over a sparse term matrix (English stop words removed)."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.cv = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9'-]+\b",
                                  lowercase=True, dtype=np.float32)
        tf = self.cv.fit_transform(docs).tocsr()
        n = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        df = np.asarray((tf > 0).sum(0)).ravel()
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        w = idf[tf.col] * tf.data * (k1 + 1) / denom
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).tocsc()

    def scores(self, query):
        q = self.cv.transform([query])
        q.data[:] = 1.0
        return np.asarray((self.W @ q.T).todense()).ravel()


def _unit(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)


def _mm(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def skyline(cands):
    """Pareto frontier over (tree, text): keep nodes no other node dominates."""
    items = sorted(cands.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
    keep, best_text = [], -1.0
    for nid, (_, t) in items:          # sorted by tree score desc
        if t > best_text:
            keep.append(nid)
            best_text = t
    return keep


class BookRetriever:
    def __init__(self, index_dir=config.INDEX_DIR):
        P = lambda n: os.path.join(index_dir, n)  # noqa: E731
        self.tree = json.load(open(P("tree.json"), encoding="utf-8"))
        nv = np.load(P("node_vecs.npz"))
        self.ids = [str(i) for i in nv["ids"] if str(i) in self.tree]
        keep = [k for k, i in enumerate(nv["ids"]) if str(i) in self.tree]
        self.vecs = _unit(nv["vecs"][keep])
        self.pos = {nid: i for i, nid in enumerate(self.ids)}
        self.bm25 = BM25([f"{self.tree[i]['title']} {self.tree[i]['text']}" for i in self.ids])
        self.section = np.array([self.tree[i]["parent"] for i in self.ids])
        self.sec_index = {}
        for k, s in enumerate(self.section):
            self.sec_index.setdefault(s, []).append(k)
        self.domain = np.array([self.tree[i]["domain"] for i in self.ids])
        self.terms = None
        if os.path.exists(P("terms.json")) and os.path.exists(P("term_vecs.npz")):
            from terms import TermGraph
            self.terms = TermGraph(self.tree)

    # ---- Formulator ----------------------------------------------------------
    def formulate(self, prompt, budget):
        raw = llm.chat([{"role": "system", "content": FORMULATOR_SYSTEM},
                        {"role": "user", "content": prompt[:6000]}],
                       budget=budget, max_tokens=512, json_mode=True)
        plan = llm.parse_json(raw) or {}
        dom = plan.get("domain") if plan.get("domain") in config.DOMAINS else None
        concepts = [str(e) for e in plan.get("concepts", []) if str(e).strip()][:6]
        queries = [str(s) for s in plan.get("queries", []) if str(s).strip()][:3]
        qtype = "calculation" if str(plan.get("qtype", "")).lower().startswith("calc") else "concept"
        return {"domain": dom, "concepts": concepts, "queries": queries, "qtype": qtype}

    # ---- full pipeline -------------------------------------------------------
    def retrieve(self, prompt, budget, use_formulator=True, plan=None, use_terms=False):
        stem, options = split_question(prompt)
        if plan is None:
            plan = (self.formulate(prompt, budget) if use_formulator
                    else {"domain": None, "concepts": [], "queries": []})
        use_terms = use_terms and self.terms is not None

        # Text_Reasoning: option-aware dense + lexical
        stem_q = stem[-2000:]
        queries = [stem_q] + [f"{stem_q[-600:]}\n{o}" for o in options] + plan["queries"]
        if plan["concepts"]:
            queries.append(", ".join(plan["concepts"]))
        n_q = len(queries)
        extra = plan["concepts"] if use_terms else []
        allv = _unit(llm.embed(queries + extra, config.EMBED_QUERY_MODEL))
        qv, cv = allv[:n_q], allv[n_q:]
        sims = self.vecs @ qv.T                         # (N, Q)
        dense = 0.5 * sims[:, 0] + 0.5 * sims.max(1)    # stem + best query
        lex = self.bm25.scores(" ".join([stem] + options + plan["concepts"] + plan["queries"]))
        text = 0.75 * _mm(dense) + 0.25 * _mm(lex)
        # Selector: soft domain filter
        if plan["domain"]:
            text = text + config.DOMAIN_BOOST * (self.domain == plan["domain"])

        # Tree_Reasoning: score sections by their chunks (max + mean of top 3)
        top = np.argsort(-text)[:400]
        sec_scores = {}
        for k in top:
            sec_scores.setdefault(self.section[k], []).append(float(text[k]))
        sec_scores = {s: max(v) + 0.3 * float(np.mean(sorted(v, reverse=True)[:3]))
                      for s, v in sec_scores.items()}
        top_secs = sorted(sec_scores, key=sec_scores.get, reverse=True)[:config.SECTION_POOL]
        hi = max(sec_scores.values()) if sec_scores else 1.0

        pool = {int(k) for k in np.argsort(-text)[:config.DENSE_POOL]}
        for s in top_secs:
            pool |= set(self.sec_index[s])
        # Graph_Reasoning (term graph): key terms matched by concepts/options -> defining chunks
        graph, hits = {}, {}
        if use_terms:
            hits = self.terms.match(plan["concepts"], options, stem, cv)
            graph = self.terms.scores(hits, plan["domain"])
            pool |= {self.pos[c] for c in sorted(graph, key=graph.get, reverse=True)[:config.TERM_POOL]
                     if c in self.pos}
        cands = {self.ids[k]: (max(sec_scores.get(self.section[k], 0.0) / hi,
                                   graph.get(self.ids[k], 0.0)), float(text[k]))
                 for k in pool}

        # Skyline_Ranker, then fill by combined score
        sky = skyline(cands)
        rank = lambda n: 0.4 * cands[n][0] + cands[n][1]  # noqa: E731
        chosen = sorted(sky, key=rank, reverse=True)[:config.MAX_CONTEXT_NODES]
        for n in sorted(cands, key=rank, reverse=True):
            if len(chosen) >= config.MIN_CONTEXT_NODES:
                break
            if n not in chosen:
                chosen.append(n)
        # fill remaining slots with the best text hits
        for n in sorted(cands, key=lambda n: cands[n][1], reverse=True):
            if len(chosen) >= config.MAX_CONTEXT_NODES:
                break
            if n not in chosen:
                chosen.append(n)

        out, size = [], 0
        for n in chosen:
            t = len(self.tree[n]["text"])
            if out and size + t > config.MAX_CONTEXT_CHARS:
                continue
            out.append(n)
            size += t
        trace = {"plan": plan, "skyline": len(sky),
                 "terms": {self.terms.surface.get(k, k): round(w, 2) for k, w in
                           sorted(hits.items(), key=lambda kv: -kv[1])[:8]} if hits else {},
                 "nodes": [{"id": n, "path": path_of(self.tree, n, short=True),
                            "tree": round(cands[n][0], 3), "text": round(cands[n][1], 3)}
                           for n in out]}
        return out, plan, trace

    def search(self, queries, lex_extra="", k=3):
        """Plain hybrid search (no LLM): top-k chunk ids for a set of queries."""
        qv = _unit(llm.embed(queries, config.EMBED_QUERY_MODEL))
        dense = (self.vecs @ qv.T).max(1)
        lex = self.bm25.scores(" ".join(queries) + " " + lex_extra)
        text = 0.75 * _mm(dense) + 0.25 * _mm(lex)
        return [self.ids[i] for i in np.argsort(-text)[:k]]

    def passage(self, n):
        return path_of(self.tree, n, short=True), self.tree[n]["text"]

    def render(self, nids):
        return "\n\n".join(
            f"[{i}] {path_of(self.tree, n, short=True)}\n{self.tree[n]['text']}"
            for i, n in enumerate(nids, 1))


JUDGE_SYSTEM = """You are the final judge for a multiple-choice exam question. Two solvers disagreed:
- Solver 1 answered from expert knowledge only.
- Solver 2 answered after reading passages from introductory college textbooks.
The passages are shown to you. Decide which option is correct:
- Trust a passage only if it directly addresses the specific concept, case, person or calculation in the question or options. Introductory textbooks often omit the exact term asked about; then a passage that merely discusses a related idea must NOT pull the answer toward a similar-sounding option.
- Otherwise rely on precise expert knowledge, and check each solver's reasoning for errors (wrong definitions, arithmetic mistakes, misread question).
- You may choose an option neither solver picked if it is clearly correct.
Reason concisely, then finish with exactly one final line: [ANSWER]: (X)"""


def judge(retriever, prompt, letters, budget, raw_llm, raw_rag, nids):
    """Arbiter call: used only when the no-context and with-context answers differ."""
    tail = lambda s: s[-2500:]  # noqa: E731
    msg = (f"Textbook passages (given to Solver 2):\n{retriever.render(nids)}\n\n"
           f"Question:\n{prompt}\n\nValid options: {', '.join(letters)}\n\n"
           f"Solver 1 (no passages):\n{tail(raw_llm)}\n\n"
           f"Solver 2 (with passages):\n{tail(raw_rag)}")
    return llm.chat([{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": msg}], budget=budget)


CONTRAST_SYSTEM = """Two solvers gave different answers to a multiple-choice question. Do NOT pick a final answer yet.
Identify the single fact, rule, definition or calculation step that decides between the two candidate options, and plan a textbook search for it.
Output JSON only:
{"issue": "one sentence: the deciding question",
 "queries": [up to 3 short search queries targeting the deciding fact],
 "assessment": {"<letter>": "what must be true for this option to be correct, and whether you believe it (yes/no/unsure)", "<letter>": "..."}}"""

VERIFY_SYSTEM = """You are the final judge for a multiple-choice exam question on which two solvers disagreed.
You receive: the deciding issue, a prior assessment of each candidate, textbook passages retrieved specifically for each candidate, and both solvers' reasoning.
Rules:
- A passage counts as evidence only if it directly states the deciding fact for this exact concept, case, person or calculation. Passages on a merely related idea are NOT evidence; ignore them rather than letting them pull the answer toward a similar-sounding option.
- If no passage directly decides it, rely on precise expert knowledge and check each solver's reasoning for concrete errors (wrong definition, misapplied rule, arithmetic slip, misread question).
- If both candidates fail on inspection, you may choose another option that is clearly correct.
Reason concisely: state the deciding fact, say which passage (by number) supports it or "no direct evidence", then finish with exactly one final line: [ANSWER]: (X)"""


def verify_pair(retriever, prompt, letters, budget, raw_llm, raw_rag, a, b, plan=None):
    """Calls 4-5: contrast the two candidates, retrieve evidence per candidate, judge."""
    tail = lambda s: s[-1500:]  # noqa: E731
    stem, options = split_question(prompt)
    opt = lambda L: options[ord(L) - 65] if ord(L) - 65 < len(options) else ""  # noqa: E731
    head = (f"Question:\n{prompt}\n\nValid options: {', '.join(letters)}\n"
            f"Candidates: ({a}) from Solver 1 (no passages), ({b}) from Solver 2 (with passages)\n\n"
            f"Solver 1:\n{tail(raw_llm)}\n\nSolver 2:\n{tail(raw_rag)}")
    raw4 = llm.chat([{"role": "system", "content": CONTRAST_SYSTEM},
                     {"role": "user", "content": head}],
                    budget=budget, max_tokens=800, json_mode=True)
    c = llm.parse_json(raw4) or {}
    issue = str(c.get("issue", "")).strip()
    queries = [str(q) for q in c.get("queries", []) if str(q).strip()][:3]
    assess = c.get("assessment") if isinstance(c.get("assessment"), dict) else {}

    # targeted retrieval (no LLM call): per candidate + deciding issue
    concepts = (plan or {}).get("concepts") or (plan or {}).get("entities") or []
    per = {}
    for L in (a, b):
        qs = [f"{stem[-500:]}\n{opt(L)}", f"{issue} {opt(L)}"] + queries
        per[L] = retriever.search(qs, lex_extra=" ".join(concepts + [opt(L)]), k=3)
    seen, blocks, k = set(), [], 0
    for L in (a, b):
        for n in per[L]:
            if n in seen:
                continue
            seen.add(n)
            k += 1
            path, text = retriever.passage(n)
            blocks.append(f"[{k}] (retrieved for option {L}) {path}\n{text[:2200]}")
    msg = (f"Deciding issue: {issue or '(not given)'}\n\n"
           "Prior assessment:\n" + "\n".join(f"({k_}) {v}" for k_, v in assess.items()) + "\n\n"
           f"Passages:\n" + "\n\n".join(blocks) + f"\n\n{head}")
    raw5 = llm.chat([{"role": "system", "content": VERIFY_SYSTEM},
                     {"role": "user", "content": msg}], budget=budget)
    return raw5, {"issue": issue, "queries": queries, "assessment": assess,
                  "verify_nodes": {L: per[L] for L in per}}


def answer(retriever, prompt, letters, budget, mode="bookrag"):
    valid = ", ".join(letters)
    if mode == "verify":    # LLM-only + BookRAG, then contrast + targeted retrieval + judge (<= 5)
        from utils import extract_letter
        raw_llm, _ = answer(retriever, prompt, letters, budget, mode="llm")
        raw_rag, trace = answer(retriever, prompt, letters, budget, mode="bookrag")
        a, b = extract_letter(raw_llm, letters), extract_letter(raw_rag, letters)
        trace = dict(trace, llm_letter=a, rag_letter=b)
        if a == b or not (a and b):
            return (raw_rag if b else raw_llm), trace
        raw, vt = verify_pair(retriever, prompt, letters, budget, raw_llm, raw_rag, a, b,
                              trace.get("plan"))
        trace.update(vt, judged=True)
        return raw, trace
    if mode == "arbiter":   # LLM-only + BookRAG, judge on disagreement (<= 4 calls)
        from utils import extract_letter
        raw_llm, _ = answer(retriever, prompt, letters, budget, mode="llm")
        raw_rag, trace = answer(retriever, prompt, letters, budget, mode="bookrag")
        a, b = extract_letter(raw_llm, letters), extract_letter(raw_rag, letters)
        trace = dict(trace, llm_letter=a, rag_letter=b)
        if a == b or not (a and b):
            return (raw_rag if b else raw_llm), trace
        raw = judge(retriever, prompt, letters, budget, raw_llm, raw_rag,
                    [n["id"] for n in trace["nodes"]])
        trace["judged"] = True
        return raw, trace
    if mode == "routed":    # question-type routing + term graph (<= 2 calls)
        if re.search(config.PASSAGE_RE, prompt, re.I):        # source excerpt: closed-book
            raw, _ = answer(retriever, prompt, letters, budget, mode="llm")
            return raw, {"route": "passage"}
        plan = retriever.formulate(prompt, budget)
        if plan["qtype"] == "calculation":
            raw = llm.chat([{"role": "system", "content": CALC_SYSTEM},
                            {"role": "user", "content": f"Question:\n{prompt}\n\nValid options: {valid}"}],
                           budget=budget)
            return raw, {"route": "calculation", "plan": plan}
        nids, plan, trace = retriever.retrieve(prompt, budget, plan=plan, use_terms=True)
        trace["route"] = "concept"
        context = retriever.render(nids)
        raw = llm.chat([{"role": "system", "content": ANSWER_SYSTEM},
                        {"role": "user", "content":
                         f"Textbook passages:\n{context}\n\nQuestion:\n{prompt}\n\nValid options: {valid}"}],
                       budget=budget)
        return raw, trace
    if mode == "llm":
        raw = llm.chat([{"role": "system", "content": LLM_ONLY_SYSTEM},
                        {"role": "user", "content": f"Question:\n{prompt}\n\nValid options: {valid}"}],
                       budget=budget)
        return raw, {}
    nids, plan, trace = retriever.retrieve(prompt, budget, use_formulator=(mode == "bookrag"))
    context = retriever.render(nids)
    raw = llm.chat([{"role": "system", "content": ANSWER_SYSTEM},
                    {"role": "user", "content":
                     f"Textbook passages:\n{context}\n\nQuestion:\n{prompt}\n\nValid options: {valid}"}],
                   budget=budget)
    return raw, trace
