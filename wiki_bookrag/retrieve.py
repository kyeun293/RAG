"""BookRAG-style query-time retrieval over the Wikipedia KB (one index per domain).

Operators (paper -> here):
  Formulator  Extract / Classify   1 Solar call: domain label(s) + entities + search query + sub-questions
  Selector    (routing)            predicted domain(s) -> that domain's index only (Ewha -> regulation pipeline)
              Select_by_Entity     query entities -> article titles (exact / embedding) -> GT-link -> chunks
  Reasoner    Graph_Reasoning      personalized PageRank on the metadata graph (kg = meta)
              Text_Reasoning       dense (Solar embedding, option-aware) + sparse BM25
              Skyline_Ranker       Pareto frontier over (graph score, text score)
  Synthesizer                      one answer call

Per question: 2 Solar calls (formulate + answer); +2 if routed to the Ewha pipeline. Always <= 5.
"""
import json
import os
import re
import threading

import numpy as np

import config
import llm
from graph_meta import MetaGraph, unit
from lexical import LexIndex

FORMULATOR_SYSTEM = """You are the retrieval planner of a multiple-choice exam question answering system. Do NOT answer the question; output JSON only.
Fields:
- "domains": the domain of the question, chosen ONLY from ["Law", "Psychology", "Business", "Philosophy", "History", "Ewha", "Other"]. Give one label; give a second only if the question truly spans two. Be decisive: nearly every exam question belongs to one of the five domains.
  Law = legal rules, doctrines, statutes, constitutional/criminal/contract/tort/property/evidence/international law, court cases and bar-exam style fact patterns.
  Psychology = cognitive, developmental, social, clinical/abnormal, personality, learning, biological psychology, research methods, therapies.
  Business = accounting, finance, economics, management, marketing, operations, business ethics and quantitative business problems (interest, NPV, costs, ratios, break-even).
  Philosophy = ethics and metaethics, applied ethics, political philosophy (justice, duties of states or societies, rights), logic and fallacies, epistemology, metaphysics, what a named philosopher argues, world religions.
  History = world, US and European history, primary-source passages and what they imply, archaeology and prehistory.
  A question about duties, rights or justice in general is Philosophy, not Law, unless it asks about legal rules, statutes or cases.
  "Ewha" = a question about the supplied Ewha Womans University academic regulations (credits, leave of absence, readmission, graduation, ...), in Korean or English.
  "Other" = only if the question clearly belongs to none of the five domains (e.g. chemistry or pure mathematics unrelated to business).
- "entities": up to 6 key concepts, doctrines, people, events or terms that an encyclopedia article would be titled by (e.g. "Promissory estoppel", "Cognitive dissonance").
- "search_query": one short keyword-rich query (at most 25 words) stating the information needed; do not include the answer options.
- "sub_questions": up to 3 separate facts to look up when the question needs several, otherwise [].
Format: {"domains": [...], "entities": [...], "search_query": "...", "sub_questions": [...]}"""

ANSWER_SYSTEM = """You answer multiple-choice exam questions (up to ten options labelled A-J) in law, psychology, business, philosophy and history.
Retrieved Wikipedia passages are provided as OPTIONAL evidence; each is labelled with its domain, article and section.
- Use a passage only if it is actually relevant to the question. Passages may be off-topic or incomplete; then rely on your own knowledge.
- Do not choose an option merely because it shares words with a passage.
- For "which is NOT / EXCEPT / false" questions, check every option. For calculations, write out each step.
Reason briefly, then finish with exactly one final line: [ANSWER]: (X)"""

ANSWER_SYSTEM_VERIFY = """You answer multiple-choice exam questions (up to ten options labelled A-J) in law, psychology, business, philosophy and history.
Step 1: decide on your best answer from your own knowledge, reasoning step by step (write out calculations).
Step 2: check the optional Wikipedia passages. Change your answer ONLY if a passage directly and clearly supports a different option. Ignore passages that merely mention related terms or support an option only by word overlap.
For "which is NOT / EXCEPT / false" questions, check every option.
Finish with exactly one final line: [ANSWER]: (X)"""

EMPTY_PLAN = {"domains": [], "entities": [], "search_query": "", "sub_questions": []}


# -----------------------------------------------------------------------------
def split_question(prompt):
    """(stem, [option texts]). Handles options on separate lines ('(A) ...', also with a leading
    space), 'A. ...' lines, and options running inline on one line ('... (A) x (B) y (C) z')."""
    body = re.sub(r"^\s*QUESTION\s*\d+\)\s*", "", prompt)
    for pat in (r"(?:^|[\n\u2028])[ \t]*\(([A-J])\)\s*", r"(?:^|[\n\u2028])[ \t]*([A-J])[.)]\s+"):
        parts = re.split(pat, body)
        if len(parts) >= 5:                                  # stem + >= 2 options
            return parts[0].strip(), [parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)]
    marks = list(re.finditer(r"\(([A-J])\)", body))        # inline: prefer the last A,B,C,... chain
    for start in [k for k, m in enumerate(marks) if m.group(1) == "A"][::-1]:
        chain, want = [], 0
        for m in marks[start:]:
            if m.group(1) == "ABCDEFGHIJ"[want]:
                chain.append(m)
                want += 1
        if len(chain) >= 2:
            ends = [m.start() for m in chain[1:]] + [len(body)]
            return (body[:chain[0].start()].strip(),
                    [body[m.end():e].strip() for m, e in zip(chain, ends)])
    return body.strip(), []


def skyline(cands):
    """Pareto frontier over (graph, text): keep chunks no other chunk dominates."""
    keep = []
    for a, (ga, ta) in cands.items():
        if not any((gb >= ga and tb >= ta) and (gb > ga or tb > ta)
                   for b, (gb, tb) in cands.items() if b != a):
            keep.append(a)
    return keep


def _top(scores, k):
    k = min(k, len(scores))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


# -----------------------------------------------------------------------------
class DomainIndex:
    """One domain's index, loaded from <root>/<domain>/."""

    def __init__(self, root, domain, kg_mode="meta"):
        d = os.path.join(root, domain.lower())
        P = lambda n: os.path.join(d, n)  # noqa: E731
        with open(P("tree.json"), encoding="utf-8") as f:
            tree = json.load(f)
        self.domain, self.docs, self.chunks = domain, tree["docs"], tree["chunks"]
        self.chunk_doc = np.fromiter((c["doc"] for c in self.chunks), dtype=np.int32,
                                     count=len(self.chunks))
        self.vecs = np.load(P("vecs.npy"), mmap_mode="r")
        self.lex = LexIndex.load(d)
        self.graph = None
        if kg_mode == "meta" and os.path.exists(P("graph.json")):
            with open(P("graph.json"), encoding="utf-8") as f:
                g = json.load(f)
            tv = np.load(P("title_vecs.npy")) if os.path.exists(P("title_vecs.npy")) else None
            self.graph = MetaGraph(g, tv)

    def dense(self, Q, block=50000):
        """max over query vectors of the cosine to every chunk (block-wise float32)."""
        out = np.empty(len(self.vecs), dtype=np.float32)
        for s in range(0, len(out), block):
            blk = np.asarray(self.vecs[s:s + block], dtype=np.float32)
            out[s:s + block] = (blk @ Q.T).max(axis=1)
        return out

    @staticmethod
    def available(root, domain):
        d = os.path.join(root, domain.lower())
        return all(os.path.exists(os.path.join(d, n)) for n in ("tree.json", "vecs.npy", "lex.npz"))


class WikiRetriever:
    def __init__(self, index_root=config.INDEX_ROOT, kg_mode="meta"):
        self.root, self.kg_mode = index_root, kg_mode
        self.available = [d for d in config.DOMAINS if DomainIndex.available(index_root, d)]
        if not self.available:
            raise RuntimeError(f"no built domain index under {index_root} (run build_index.py)")
        self._cache, self._lock = {}, threading.Lock()

    def domain_index(self, domain):
        with self._lock:
            if domain not in self._cache:
                self._cache[domain] = DomainIndex(self.root, domain, self.kg_mode)
            return self._cache[domain]

    # ---- Formulator ----------------------------------------------------------
    def formulate(self, prompt, budget):
        raw = llm.chat([{"role": "system", "content": FORMULATOR_SYSTEM},
                        {"role": "user", "content": prompt}],
                       budget=budget, max_tokens=1024, json_mode=True)
        plan = llm.parse_json(raw) or {}
        doms = plan.get("domains") or plan.get("domain") or []
        doms = [doms] if isinstance(doms, str) else doms
        canon = {l.lower(): l for l in config.LABELS}
        domains = list(dict.fromkeys(
            canon[str(x).strip().lower()] for x in doms if str(x).strip().lower() in canon))
        as_list = lambda v: [str(x) for x in v if str(x).strip()] if isinstance(v, list) else []  # noqa: E731
        return {"domains": domains[:config.MAX_DOMAINS_PER_QUESTION],
                "entities": as_list(plan.get("entities"))[:6],
                "search_query": str(plan.get("search_query") or "").strip(),
                "sub_questions": as_list(plan.get("sub_questions"))[:3], "raw": raw}

    def pick_domains(self, plan, domain_mode="llm"):
        if domain_mode == "all":
            return list(self.available)
        picked = [d for d in plan["domains"] if d in self.available]
        return picked or list(self.available)               # Other / unparsable -> search everything

    # ---- retrieval -------------------------------------------------------------
    def retrieve(self, prompt, budget, domain_mode="llm", plan=None):
        stem, options = split_question(prompt)
        plan = plan or self.formulate(prompt, budget)
        domains = self.pick_domains(plan, domain_mode)

        queries = [plan["search_query"], stem]
        if config.OPTION_AWARE:
            queries += [f"{stem}\n{o}" for o in options]
        queries += plan["sub_questions"]
        queries = list(dict.fromkeys(q for q in queries if q))
        qv = unit(llm.embed(queries + plan["entities"], config.EMBED_QUERY_MODEL))
        Q, E = qv[:len(queries)], qv[len(queries):]
        lex_query = " ".join([plan["search_query"], stem] + options + plan["entities"])

        cands = {}                                           # chunk id -> (graph, text, domain, pos)
        for rank_i, dom in enumerate(domains):
            ix = self.domain_index(dom)
            dense = ix.dense(Q)
            lex = ix.lex.scores(lex_query)
            lex = lex / (float(lex.max()) or 1.0)
            text = config.DENSE_WEIGHT * dense + (1 - config.DENSE_WEIGHT) * lex
            if rank_i == 0 and len(domains) > 1:
                text = text + config.DOMAIN_PRIOR
            g = np.zeros(len(text), dtype=np.float32)
            if ix.graph is not None and plan["entities"]:
                seeds = ix.graph.match(plan["entities"], E)
                doc_score = ix.graph.ppr(seeds)
                if doc_score.max() > 0:
                    g = (doc_score / doc_score.max())[ix.chunk_doc]
            pool = set(_top(text, config.DENSE_POOL).tolist())
            if g.max() > 0:
                gi = np.nonzero(g > 0)[0]
                pool |= set(gi[_top(0.5 * g[gi] + text[gi], config.GRAPH_POOL)].tolist())
            for pos in pool:
                cid = ix.chunks[pos]["id"]
                if cid not in cands or text[pos] > cands[cid][1]:
                    cands[cid] = (float(g[pos]), float(text[pos]), dom, int(pos))

        # Skyline_Ranker, then fill by rank up to CONTEXT_NODES (<= MAX_CHUNKS_PER_DOC per article)
        pairs = {c: (v[0], v[1]) for c, v in cands.items()}
        sky = skyline(pairs)
        wg = config.GRAPH_RANK_WEIGHT
        rank = lambda c: pairs[c][0] * wg + pairs[c][1]  # noqa: E731
        per_doc = {}

        def doc_key(c):
            _, _, dom, pos = cands[c]
            return dom, int(self.domain_index(dom).chunk_doc[pos])

        chosen = []
        for c in sorted(sky, key=rank, reverse=True) + sorted(pairs, key=rank, reverse=True):
            if c in chosen or per_doc.get(doc_key(c), 0) >= config.MAX_CHUNKS_PER_DOC:
                continue
            if len(chosen) >= config.MAX_CONTEXT_NODES or (
                    len(chosen) >= config.CONTEXT_NODES and c not in sky):
                continue
            chosen.append(c)
            per_doc[doc_key(c)] = per_doc.get(doc_key(c), 0) + 1
        picked, size = [], 0
        for c in chosen:
            _, _, dom, pos = cands[c]
            n = len(self.domain_index(dom).chunks[pos]["t"])
            if picked and size + n > config.MAX_CONTEXT_CHARS:
                continue
            picked.append(c)
            size += n
        trace = {"plan": {k: v for k, v in plan.items() if k != "raw"}, "domains_used": domains,
                 "skyline": len(sky),
                 "nodes": [{"id": c, "domain": cands[c][2], "graph": round(cands[c][0], 3),
                            "text": round(cands[c][1], 3),
                            "title": self.domain_index(cands[c][2]).docs[
                                int(self.domain_index(cands[c][2]).chunk_doc[cands[c][3]])]["title"]}
                           for c in picked]}
        return [(cands[c][2], cands[c][3]) for c in picked], plan, trace

    def render(self, picks):
        """Group chunks of the same article (articles ordered by best rank, chunks in text order)."""
        order, groups = [], {}
        for dom, pos in picks:
            ix = self.domain_index(dom)
            key = (dom, int(ix.chunk_doc[pos]))
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(pos)
        blocks, i = [], 0
        for dom, doc in order:
            ix = self.domain_index(dom)
            for pos in sorted(groups[(dom, doc)]):
                i += 1
                ch = ix.chunks[pos]
                blocks.append(f"[{i}] {dom} > {ix.docs[doc]['title']} > {ch['h']}\n{ch['t']}")
        return "\n\n".join(blocks)


# -----------------------------------------------------------------------------
def answer(retriever, prompt, letters, budget, mode="rag", domain_mode="llm", ewha=None):
    """-> (raw model output, trace).  mode = rag | llm_only (no retrieval, 1 call)."""
    valid = ", ".join(letters)
    if mode == "rag" and config.RAG_MAX_PROMPT_CHARS and len(prompt) > config.RAG_MAX_PROMPT_CHARS:
        mode = "llm_only"                                     # long passage/scenario questions: no retrieval
        gate = "length"
    else:
        gate = None
    if mode == "llm_only":
        context, trace = "(none)", {"mode": "llm_only", **({"gated": gate} if gate else {})}
    else:
        plan = retriever.formulate(prompt, budget)
        if plan["domains"][:1] == ["Ewha"] and domain_mode == "llm":
            if ewha is not None:                              # Ewha regulation BookRAG
                raw, sub = ewha.answer(prompt, letters, budget)
                return raw, {"route": "ewha", "plan": {k: v for k, v in plan.items() if k != "raw"},
                             "ewha": sub}
            context, trace = "(none)", {"route": "ewha-unavailable",
                                        "plan": {k: v for k, v in plan.items() if k != "raw"}}
        elif domain_mode == "llm" and (
                (config.OTHER_POLICY == "closed" and not [d for d in plan["domains"] if d in retriever.available])
                or (config.RAG_DOMAINS and not any(d in config.RAG_DOMAINS for d in plan["domains"][:1]))):
            why = ("closed-domain-policy" if [d for d in plan["domains"] if d in retriever.available]
                   else "closed-no-domain")
            context, trace = "(none)", {"route": why, "plan": {k: v for k, v in plan.items() if k != "raw"}}
        else:
            picks, plan, trace = retriever.retrieve(prompt, budget, domain_mode, plan=plan)
            context = retriever.render(picks) or "(none)"
            best = max((n["text"] for n in trace["nodes"]), default=0.0)
            trace["best_text"] = best
            if config.RAG_MIN_SCORE and best < config.RAG_MIN_SCORE:      # retrieval not confident
                context, trace["gated"] = "(none)", True
    verify = config.ANSWER_STYLE == "verify"
    if verify:
        user = (f"Question:\n{prompt}\n\nValid options: {valid}\n\n"
                f"Optional passages (may be irrelevant):\n{context}")
    else:
        user = f"Retrieved passages:\n{context}\n\nQuestion:\n{prompt}\n\nValid options: {valid}"
    raw = llm.chat([{"role": "system", "content": ANSWER_SYSTEM_VERIFY if verify else ANSWER_SYSTEM},
                    {"role": "user", "content": user}], budget=budget)
    return raw, trace
