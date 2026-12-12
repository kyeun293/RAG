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
import time

import numpy as np

import config
import llm
from utils import extract_letter
from graph_meta import MetaGraph, unit
from lexical import LexIndex

FORMULATOR_SYSTEM = """You are the retrieval planner of a multiple-choice exam question answering system. Do NOT answer the question; output JSON only.
Fields:
- "domains": the domain of the question, chosen ONLY from ["Law", "Psychology", "Business", "Philosophy", "History", "Ewha"]. Give one label; give a second only if the question truly spans two. Be decisive: nearly every exam question belongs to one of the five domains.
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

CONCISE_RULE = ("Reason efficiently: work out the answer once, check it once, then commit. Do not keep re-opening "
                "a decision you have already made or re-reading the options again and again; when two options both "
                "seem plausible, pick the better one and finish.")

LAW_RULE = ("This is a law question. Identify the one controlling legal issue and the governing rule, apply it to the "
            "decisive facts in a few sentences, and eliminate options that misstate the rule or the facts. Do not write "
            "a full analysis of every option or argue both sides at length: bar-exam questions have one best answer "
            "even when several options look partly right, so choose the one that best fits the rule and commit.")

RICH_FIELDS = """
- "rewrites": 2-3 alternative search queries written in the vocabulary of encyclopedia (Wikipedia) articles: replace everyday wording with the technical term, doctrine, theory or named concept (e.g. "the company broke its promise" -> "breach of contract"), and aim each query at a different concept needed to judge the options. Do not include the answer options verbatim.
- "hypothetical": 1-2 sentences written like a Wikipedia article passage stating the fact, rule or theory that would settle this question (it may be inexact; it is used only for searching)."""
FORMULATOR_SYSTEM_RICH = FORMULATOR_SYSTEM.replace(
    '\nFormat: {"domains": [...], "entities": [...], "search_query": "...", "sub_questions": [...]}',
    RICH_FIELDS + '\nFormat: {"domains": [...], "entities": [...], "search_query": "...", "sub_questions": [...], '
    '"rewrites": [...], "hypothetical": "..."}')
assert FORMULATOR_SYSTEM_RICH != FORMULATOR_SYSTEM

DOMAIN_REWRITE_GUIDE = """
Write "search_query", "rewrites" and "hypothetical" in the way articles of the domain you chose name things:
  Law: the legal doctrine, rule, cause of action or defense and its area of law (e.g. "hearsay exception dying declaration", "adverse possession requirements").
  Psychology: the theory, researcher, phenomenon, disorder, therapy or test (e.g. "Piaget preoperational stage", "classical conditioning extinction").
  Business: the concept, model, accounting rule or formula (e.g. "net present value", "Porter's five forces"); for a calculation, the formula or definition it uses.
  Philosophy: the philosopher, the work and the concept or argument (e.g. "Kant categorical imperative", "Mill harm principle"); for religions, the tradition and its term.
  History: the event, period, place and people, or the author and document of a quoted source (e.g. "Treaty of Versailles 1919 reparations")."""
FORMULATOR_SYSTEM_RICH_DOM = FORMULATOR_SYSTEM_RICH.replace(
    '\nFormat: {"domains"', DOMAIN_REWRITE_GUIDE + '\nFormat: {"domains"', 1)
assert FORMULATOR_SYSTEM_RICH_DOM != FORMULATOR_SYSTEM_RICH

RICH2_FIELDS = RICH_FIELDS + """
- "option_entities": up to 6 encyclopedia article titles for the named concepts that appear in the answer options and must be told apart (theories, doctrines, people, works, events, effects, e.g. "Self-perception theory", "Hearsay"). Use [] when the options are numbers, dates or plain statements without a named concept.
- "needs_retrieval": false ONLY when the question is fully solvable from the information it gives, by calculation or logic (e.g. interest, NPV, ratios, depreciation, break-even, a fully stated syllogism); true whenever outside knowledge (a fact, rule, definition, theory or historical context) could help."""
FORMULATOR_SYSTEM_RICH2 = FORMULATOR_SYSTEM.replace(
    '\nFormat: {"domains": [...], "entities": [...], "search_query": "...", "sub_questions": [...]}',
    RICH2_FIELDS + '\nFormat: {"domains": [...], "entities": [...], "search_query": "...", "sub_questions": [...], '
    '"rewrites": [...], "hypothetical": "...", "option_entities": [...], "needs_retrieval": true}')
assert FORMULATOR_SYSTEM_RICH2 != FORMULATOR_SYSTEM

EMPTY_PLAN = {"domains": [], "entities": [], "search_query": "", "sub_questions": [], "rewrites": [], "hypothetical": ""}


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
        if domain.startswith("TB:"):
            import textbook_index
            return textbook_index.load()[domain[3:]]
        with self._lock:
            if domain not in self._cache:
                self._cache[domain] = DomainIndex(self.root, domain, self.kg_mode)
            return self._cache[domain]

    # ---- Formulator ----------------------------------------------------------
    def formulate(self, prompt, budget):
        reasoning = llm.stage_reasoning(config.FORMULATOR_REASONING)
        reasoning_on = config.FORMULATOR_REASONING not in (None, "none", "off")
        plan = self._formulate_once(prompt, budget, reasoning, config.MAX_TOKENS if reasoning_on else 1024)
        # reasoning sometimes tries to solve the question and uses all max_tokens before the JSON:
        # one more call without reasoning (keeping at least 2 calls for the answer + its retry)
        if reasoning_on and not plan["domains"] and budget.left >= 3:
            first = plan["formulator_call"]
            plan = self._formulate_once(prompt, budget, "none", 1024)
            plan["formulator_fallback"] = {"first_call": first}
        return plan

    def _formulate_once(self, prompt, budget, reasoning, max_tokens):
        system = {"rich": FORMULATOR_SYSTEM_RICH, "rich2": FORMULATOR_SYSTEM_RICH2,
                  "rich_dom": FORMULATOR_SYSTEM_RICH_DOM}.get(
            config.FORMULATOR_STYLE, FORMULATOR_SYSTEM)
        raw = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": prompt}],
                       budget=budget, json_mode=True, max_tokens=max_tokens, reasoning=reasoning)
        fmeta = llm.last_meta()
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
                "sub_questions": as_list(plan.get("sub_questions"))[:3],
                "rewrites": as_list(plan.get("rewrites"))[:3],
                "hypothetical": str(plan.get("hypothetical") or "").strip(),
                "option_entities": as_list(plan.get("option_entities"))[:6],
                "needs_retrieval": plan.get("needs_retrieval") is not False
                                   and str(plan.get("needs_retrieval")).strip().lower() != "false",
                "raw": raw,
                "formulator_call": fmeta}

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
        queries += plan.get("rewrites", []) + ([plan["hypothetical"]] if plan.get("hypothetical") else [])
        queries = list(dict.fromkeys(q for q in queries if q))
        ents = list(dict.fromkeys(plan["entities"] + plan.get("option_entities", [])))   # graph seeds
        qv = unit(llm.embed(queries + ents, config.EMBED_QUERY_MODEL))
        Q, E = qv[:len(queries)], qv[len(queries):]
        lex_query = " ".join([plan["search_query"], stem] + options + ents + plan.get("rewrites", []))

        cands = {}                                           # chunk id -> (graph, text, domain, pos)
        search = [(i, d) for i, d in enumerate(domains)]
        if config.KB_SOURCES in ("wiki+tb", "tb"):
            import textbook_index
            tb = textbook_index.load()
            tbs = [(i, "TB:" + d) for i, d in enumerate(domains) if d in tb]
            search = tbs if config.KB_SOURCES == "tb" else search + tbs
        for rank_i, dom in search:
            ix = self.domain_index(dom)
            dense = ix.dense(Q)
            lex = ix.lex.scores(lex_query)
            lex = lex / (float(lex.max()) or 1.0)
            text = config.DENSE_WEIGHT * dense + (1 - config.DENSE_WEIGHT) * lex
            if rank_i == 0 and len(domains) > 1:
                text = text + config.DOMAIN_PRIOR
            g = np.zeros(len(text), dtype=np.float32)
            if ix.graph is not None and ents:
                seeds = ix.graph.match(ents, E)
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
                src = f"Textbook ({dom[3:]})" if dom.startswith("TB:") else dom
                blocks.append(f"[{i}] {src} > {ix.docs[doc]['title']} > {ch['h']}\n{ch['t']}")
        return "\n\n".join(blocks)


def route_domains(prompt, plan, budget, available):
    """config.DOMAIN_SOURCE == "router": replace plan["domains"] with the router's top-k.
    Ewha (rule or LLM top-1) -> ["Ewha"]; otherwise the k best wiki domains by router score.
    Router failure (parse fail / no budget) keeps the formulator's domains."""
    import domain_router as dr                        # lazy: domain_router imports retrieve lazily too
    info = {"formulator_domains": list(plan["domains"])}
    rule = dr.rule_route(prompt)
    if rule:
        plan["domains"], info["source"] = [rule], "rule"
        return plan, info
    scores, raw = (None, "")
    if budget is None or budget.left > 1:            # keep at least one call for the answer
        try:
            scores, raw = dr.get_scores(prompt, budget, retries=0)
        except Exception as exc:                      # noqa: BLE001
            info["error"] = f"{type(exc).__name__}: {exc}"
    info["raw"] = raw
    if scores is None:
        info["source"] = "formulator-fallback"
        return plan, info
    info["scores"] = dict(zip(dr.DOMAINS, scores))
    order = [dr.DOMAINS[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
    if order[0] == "Ewha":
        plan["domains"] = ["Ewha"]
    else:
        sc = dict(zip(dr.DOMAINS, scores))
        ranked = [d for d in order if d in available]
        plan["domains"] = ranked[:1] + [d for d in ranked[1:max(1, config.DOMAIN_TOPK)]
                                        if sc[d] >= config.DOMAIN_MIN_SCORE]
    info["source"] = "router"
    return plan, info


# -----------------------------------------------------------------------------
COMMIT_SYSTEM = "Answer the multiple-choice question. Reply with ONLY one line: [ANSWER]: (X)"


def _carry_call(user, valid, tails, budget):
    """one no-reasoning call that commits to an option from earlier (cut-off) analyses."""
    parts = "\n\n".join(f"Earlier analysis {i + 1} (cut off before the answer; last part only):\n...{t}"
                        for i, t in enumerate(tails))
    retry_user = (f"{user}\n\n{parts}\n\n"
                  f"Using {'these analyses' if len(tails) > 1 else 'that analysis'}, commit to the single best "
                  f"option now. Valid options: {valid}")
    return llm.chat([{"role": "system", "content": COMMIT_SYSTEM}, {"role": "user", "content": retry_user}],
                    budget=budget, max_tokens=64, reasoning="none")


def _truncation_vote(messages, system, user, valid, letters, thought1, budget, trace):
    """first answer was cut off: spend at most 3 more calls (5 in total).
       call 3: a second reasoning attempt.
         finished -> call 4 carry(analysis 1), call 5 no-reasoning answer; majority of 3, tie -> the finished answer
         cut off  -> call 4 carry(analysis 1 + analysis 2) -> answer
    """
    n = config.CARRY_REASONING_CHARS
    raw2 = llm.chat(messages, budget=budget, reasoning=llm.stage_reasoning(config.ANSWER_REASONING))
    meta2, thought2 = llm.last_meta(), llm.last_reasoning()
    l2 = extract_letter(raw2, letters)
    info = {"second_finish_reason": meta2.get("finish_reason"), "second_letter": l2}
    if l2 is not None:
        votes = [l2]
        if budget.left >= 1:
            votes.append(extract_letter(_carry_call(user, valid, [thought1[-n:]], budget), letters))
        if budget.left >= 1:
            nr = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                          budget=budget, reasoning="none")
            votes.append(extract_letter(nr, letters))
        valid_votes = [v for v in votes if v]
        final = l2
        for v in set(valid_votes):
            if valid_votes.count(v) >= 2:
                final = v
        info.update(votes=votes, final=final, path="second_finished")
        out = f"[ANSWER]: ({final})"
    else:
        tails = [thought1[-(n // 2):]] + ([thought2[-(n // 2):]] if thought2 else [])
        out = _carry_call(user, valid, tails, budget)
        info.update(final=extract_letter(out, letters), path="both_cut_off", tails=len(tails))
        if info["final"] is None:
            out = raw2
    trace["vote"] = info
    return out


# ----------------------------------------------------------------------------- domain-adaptive answering
# Formulator's top domain decides how many answer agents a question gets (budget 5 incl. the formulator):
#   Business               : student (no passages, + carry) -> calculation teacher                <= 4
#   Psychology, Philosophy : student A (passages) + student B (closed-book) -> teacher if they differ <= 4
#   Law, History, other    : A + B -> teacher if they differ -> final check                          <= 5
TEACHER_SYSTEM = """You are the teacher who settles a multiple-choice exam question that two students answered.
You get the question, optional encyclopedia passages, and each student's answer with their reasoning (a reasoning
may be cut off). The students disagree or one did not finish. Do not trust either student by default: check the
disputed points yourself against what you know and the passages, then decide. Reason briefly.
Finish with exactly one final line: [ANSWER]: (X)"""

CALC_TEACHER_SYSTEM = """You check a student's solution to a multiple-choice business/economics question.
Recompute every step yourself: the formula used, each number taken from the question, and each arithmetic step.
Keep the student's answer unless you find a specific error (wrong formula, misread number, arithmetic mistake);
in that case give the corrected option. Reason briefly.
Finish with exactly one final line: [ANSWER]: (X)"""

FINAL_CHECK_SYSTEM = """You give a final check of a chosen answer to a multiple-choice exam question.
Keep the chosen answer unless you find a clear, specific error in it (a misstated rule or fact, a misread detail of
the question, a calculation mistake). Do not switch answers on a vague doubt. Reason briefly.
Finish with exactly one final line: [ANSWER]: (X)"""

ADAPTIVE_GROUP = {"Business": "calc", "Psychology": "pair", "Philosophy": "pair",
                  "Law": "pair_check", "History": "pair_check"}


def _student(system, user, valid, letters, budget, carry=True):
    """one reasoning answer; carry the cut-off reasoning into a 1-line commit call when allowed."""
    raw = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                   budget=budget, reasoning=llm.stage_reasoning(config.ANSWER_REASONING))
    meta, thought = llm.last_meta(), llm.last_reasoning()
    out = {"letter": extract_letter(raw, letters), "raw": raw, "thought": thought,
           "finish": meta.get("finish_reason"), "carried": False}
    if out["letter"] is None and carry and thought and budget.left >= 1:
        out["letter"] = extract_letter(_carry_call(user, valid, [thought[-config.CARRY_REASONING_CHARS:]], budget),
                                       letters)
        out["carried"] = True
    return out


def _work(s, n=3000):
    """what a teacher sees of a student's work: the written solution, else the end of the reasoning."""
    text = (s["raw"] or "").strip()
    if len(text) < 80 and s["thought"]:
        text = "(reasoning, last part)\n..." + s["thought"][-n:]
    return text[-n:] + f"\n=> answer: ({s['letter']})" if s["letter"] else text[-n:] + "\n=> (no answer given)"


def _teacher(system, user, budget, letters):
    raw = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                   budget=budget, reasoning=llm.stage_reasoning(config.ANSWER_REASONING))
    return extract_letter(raw, letters), llm.last_meta().get("finish_reason")


ADAPTIVE_GROUP_V2 = {"Business": "single"}     # v2: Business = the normal single answer (teacher never helped there)

TEACHER_PICK_SYSTEM = """You are the teacher who settles a multiple-choice exam question that two students answered
differently. You get the question, optional encyclopedia passages, and each student's written work.
Compare the two answers on the disputed point only and pick the correct one (it may also be a third option if both
are clearly wrong). Do not explain at length.
Finish with exactly one final line: [ANSWER]: (X)"""


def adaptive_answer(system, user, closed_user, question, valid, letters, budget, domain, trace):
    """v2 (12/12): student A (passages) + student B (closed-book), no carry for the students.
    both answered & agree -> done; both answered & differ -> teacher, reasoning none (cannot be cut off);
    only one answered -> that answer; none answered -> one carry call with both cut-off reasonings.
    Max calls: formulator 1 + 2 students + 1 = 4."""
    info = {"group": "pair_v2"}
    a = _student(system, user, valid, letters, budget, carry=False)
    b = _student(system, closed_user, valid, letters, budget, carry=False)
    info.update(a=a["letter"], b=b["letter"], a_finish=a["finish"], b_finish=b["finish"])
    if a["letter"] and b["letter"]:
        if a["letter"] == b["letter"]:
            final, info["case"] = a["letter"], "agree"
        else:
            final, info["case"] = a["letter"], "teacher"
            if budget.left >= 1:
                raw = llm.chat([{"role": "system", "content": TEACHER_PICK_SYSTEM},
                                {"role": "user", "content": f"{user}\n\n[Student A]\n{_work(a)}\n\n[Student B]\n{_work(b)}"}],
                               budget=budget, reasoning="none")
                t = extract_letter(raw, letters)
                info["teacher"] = t
                final = t or final
    elif a["letter"] or b["letter"]:
        final, info["case"] = a["letter"] or b["letter"], "one"
        cut = b if a["letter"] else a
        if config.ADAPTIVE_EXTRA and cut["thought"] and budget.left >= 1:
            # v3: get the cut-off student's answer too (carry); differ -> teacher picks (reasoning none). max 5 calls
            c = extract_letter(_carry_call(user, valid, [cut["thought"][-config.CARRY_REASONING_CHARS:]], budget), letters)
            info["cut_carry"] = c
            if c and c != final and budget.left >= 1:
                cut = dict(cut, letter=c)
                sa, sb = (a, cut) if a["letter"] else (cut, b)
                raw = llm.chat([{"role": "system", "content": TEACHER_PICK_SYSTEM},
                                {"role": "user", "content": f"{user}\n\n[Student A]\n{_work(sa)}\n\n[Student B]\n{_work(sb)}"}],
                               budget=budget, reasoning="none")
                t = extract_letter(raw, letters)
                info["teacher"] = t
                final = t or final
    else:
        final, info["case"] = None, "carry"
        tails = [s["thought"][-config.CARRY_REASONING_CHARS // 2:] for s in (a, b) if s["thought"]]
        if tails and budget.left >= 1:
            final = extract_letter(_carry_call(user, valid, tails, budget), letters)
    info["final"] = final
    trace["adaptive"] = info
    return f"[ANSWER]: ({final})" if final else ""


def answer(retriever, prompt, letters, budget, mode="rag", domain_mode="llm", ewha=None):
    """-> (raw model output, trace).  mode = rag | llm_only (no retrieval, 1 call)."""
    valid = ", ".join(letters)
    route_info = None
    plan = None
    if mode == "rag" and config.RAG_MAX_PROMPT_CHARS and len(prompt) > config.RAG_MAX_PROMPT_CHARS:
        mode = "llm_only"                                     # long passage/scenario questions: no retrieval
        gate = "length"
    else:
        gate = None
    if mode == "llm_only":
        context, trace = "(none)", {"mode": "llm_only", **({"gated": gate} if gate else {})}
    else:
        if config.EWHA_BY_RULE and domain_mode == "llm":
            import domain_router as dr
            if dr.rule_route(prompt) == "Ewha":              # Korean text / the school name -> Ewha, no LLM call
                rule_plan = {**EMPTY_PLAN, "domains": ["Ewha"]}
                if ewha is not None:
                    raw, sub = ewha.answer(prompt, letters, budget)
                    return raw, {"route": "ewha", "ewha_by": "rule", "plan": rule_plan, "ewha": sub}
                plan = rule_plan
        if plan is None:
            plan = retriever.formulate(prompt, budget)
            if config.EWHA_BY_RULE and domain_mode == "llm":   # the rule alone decides Ewha
                plan["domains"] = [d for d in plan["domains"] if d != "Ewha"]
        if config.DOMAIN_SOURCE == "router" and domain_mode == "llm" and plan["domains"][:1] != ["Ewha"]:
            plan, route_info = route_domains(prompt, plan, budget, retriever.available)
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
        elif config.RETRIEVAL_GATING and plan.get("needs_retrieval") is False:
            context, trace = "(none)", {"route": "no-retrieval-needed",      # calculation / self-contained
                                        "plan": {k: v for k, v in plan.items() if k != "raw"}}
        else:
            t0 = time.time()
            picks, plan, trace = retriever.retrieve(prompt, budget, domain_mode, plan=plan)
            trace["retrieve_sec"] = round(time.time() - t0, 3)          # embedding + index search
            context = retriever.render(picks) or "(none)"
            best = max((n["text"] for n in trace["nodes"]), default=0.0)
            trace["best_text"] = best
            if config.RAG_MIN_SCORE and best < config.RAG_MIN_SCORE:      # retrieval not confident
                context, trace["gated"] = "(none)", True
    if route_info is not None:
        trace["router"] = route_info
    verify = config.ANSWER_STYLE == "verify"
    if verify:
        user = (f"Question:\n{prompt}\n\nValid options: {valid}\n\n"
                f"Optional passages (may be irrelevant):\n{context}")
    else:
        user = f"Retrieved passages:\n{context}\n\nQuestion:\n{prompt}\n\nValid options: {valid}"
    system = ANSWER_SYSTEM_VERIFY if verify else ANSWER_SYSTEM
    if config.ANSWER_CONCISE:
        system += "\n" + CONCISE_RULE
    if config.LAW_CONCISE and plan and (plan.get("domains") or [None])[0] == "Law":
        system += "\n" + LAW_RULE
        trace["law_rule"] = True
    messages =[{"role": "system", "content": system},
                {"role": "user", "content": user}]
    if config.ANSWER_MODE == "adaptive" and plan is not None:
        top = ([d for d in plan.get("domains", []) if d != "Ewha"] or ["Other"])[0]
        if ADAPTIVE_GROUP_V2.get(top) != "single":
            question = f"Question:\n{prompt}\n\nValid options: {valid}"
            raw = adaptive_answer(system, user, question, question, valid, letters, budget, top, trace)
            return raw, trace
    raw = llm.chat(messages, budget=budget, reasoning=llm.stage_reasoning(config.ANSWER_REASONING))
    meta = llm.last_meta()
    trace["answer_call"] = meta                      # finish_reason == "length": reasoning ate max_tokens
    thought = llm.last_reasoning()
    if (config.TRUNCATION_REASON_RETRY and extract_letter(raw, letters) is None and thought
            and budget.left >= 2):                    # keep one call for the no-reasoning fallback below
        tail = thought[-config.CARRY_REASONING_CHARS:]
        cont_user = (f"{user}\n\nYour earlier analysis of this question was cut off before you gave the answer "
                     f"({'last part shown' if len(thought) > len(tail) else 'complete'}):\n...{tail}\n\n"
                     "Do not start over. Settle the remaining point briefly, then finish with exactly one final "
                     "line: [ANSWER]: (X)")
        cont_system = system if CONCISE_RULE in system else system + "\n" + CONCISE_RULE
        cont = llm.chat([{"role": "system", "content": cont_system},
                         {"role": "user", "content": cont_user}],
                        budget=budget, reasoning=llm.stage_reasoning(config.ANSWER_REASONING))
        cmeta = llm.last_meta()
        trace["reason_retry"] = {**cmeta, "carried_chars": len(tail),
                                 "answered": extract_letter(cont, letters) is not None}
        if extract_letter(cont, letters) is not None:
            raw = cont
        else:
            thought = llm.last_reasoning() or thought   # newest analysis for the final no-reasoning call
    if config.TRUNCATION_VOTE and extract_letter(raw, letters) is None and thought and budget.left >= 2:
        raw = _truncation_vote(messages, system, user, valid, letters, thought, budget, trace)
    if config.RETRY_ON_NO_ANSWER and extract_letter(raw, letters) is None and budget.left > 0:
        if config.TRUNCATION_RETRY == "carry" and thought:
            tail = thought[-config.CARRY_REASONING_CHARS:]
            retry_user = (f"{user}\n\nYour earlier analysis of this question (cut off before you gave the answer; "
                          f"{'last part only' if len(thought) > len(tail) else 'complete'}):\n...{tail}\n\n"
                          f"Using that analysis, commit to the single best option now. Valid options: {valid}")
        else:
            retry_user = user
        retry = llm.chat([{"role": "system", "content": "Answer the multiple-choice question. Reply with ONLY one line: [ANSWER]: (X)"},
                          {"role": "user", "content": retry_user}],
                         budget=budget, max_tokens=64, reasoning="none")
        trace["retry"] = {"first_finish_reason": meta.get("finish_reason"), "first_chars": len(raw),
                          "style": config.TRUNCATION_RETRY if retry_user is not user else "plain",
                          "reasoning_chars": len(thought)}
        if extract_letter(retry, letters) is not None:
            raw = retry
    return raw, trace
