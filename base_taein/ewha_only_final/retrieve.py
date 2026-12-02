"""Query-time pipeline (BookRAG-style, without the entity graph).

    Formulator (+ query rewriting, HyDE)      1 LLM call
    Hybrid retrieval over the document tree   0 LLM calls
        rule filters (제N조, dates -> 부칙, 별표) + dense + char-bigram BM25
        + structural edges + Skyline ranking
    Solver (reasoning mode)                   1 LLM call
    Backup Solver (only if no answer)         0-1 LLM call
    Verifier                                  1 LLM call
    Judge (only on disagreement)              0-1 LLM call

Calls per question: 3 / 4 / 5 (never more than config.MAX_LLM_CALLS_PER_QUESTION).
"""
import json
import math
import os
import re
from collections import Counter

import numpy as np

import config
import llm
from tree import REF_RE, dates_in, path_of
from utils import extract_letter

FORMULATOR_SYSTEM = """너는 이화여자대학교 학칙 질의의 검색 계획을 세운다. 답을 풀지 말고 계획만 JSON으로 출력하라.
- type: "single"(한 조항으로 답함) | "multi"(여러 조항/부칙/별표를 결합하거나 계산 필요) | "global"(문서 전체에서 여러 항목을 찾아 세거나 비교)
- entities: 질문과 보기에서 학칙 검색에 쓸 핵심 개념 (예: "재입학", "통산 휴학기간", "학사경고", "계절학기 학점")
- sub_questions: multi/global이면 학칙에서 각각 찾아야 할 하위 질문 (최대 4개), single이면 []
- focus: 근거가 있을 곳 목록, 값은 "본칙" | "부칙" | "별표"
- rewrites: 학칙 원문에 나올 법한 표현으로 바꾼 검색 질의 2~3개. 질문의 일상어를 학칙 용어로 바꾸고(예: "학교를 쉬다" -> "휴학"), 보기 비교에 필요한 조항을 각각 겨냥하라.
- hypothetical: 이 질문의 근거가 될 학칙 조문을 상상해 학칙 문체로 1~2문장 작성 (정확하지 않아도 됨; 검색에만 쓰임)
형식: {"type": "...", "entities": [...], "sub_questions": [...], "focus": [...], "rewrites": [...], "hypothetical": "..."}"""

SOLVER_SYSTEM = """You answer multiple-choice questions about the Ewha Womans University regulations (이화여자대학교 학칙, 2017. 8. 16. 개정).
Use the retrieved passages as the primary evidence; each is labeled with its location (본칙 조문 / 부칙 / 별표).
- 본칙 = current rules. 부칙(날짜) = transitional rules and effective dates (시행일) of each amendment.
- For calculations (grades, credits, years, counts), write out each step explicitly.
- For "옳지 않은 것 / 아닌 것" questions, check every option against the passages.
Reason briefly in Korean, then finish with exactly one final line: [ANSWER]: (X)"""

VERIFIER_SYSTEM = """너는 이화여자대학교 학칙 객관식 문제의 검증자다. 다른 풀이자가 쓴 답안을 학칙 근거로 엄격히 검증한다.
- 보기를 하나씩 근거 조문(번호 [n]으로 인용)과 대조해 참/거짓을 판정하라.
- 계산(성적, 학점, 연한, 횟수 등)이 있으면 풀이자의 각 단계를 근거 조문의 숫자로 다시 계산하라.
- 질문의 조건(예외, 단서 조항, 부칙의 경과규정, 시행일)을 빠뜨리지 않았는지 확인하라.
- 판정에 필요한 조문이 제시된 근거에 없으면 missing에 그 조문을 찾을 검색 질의를 쓰라 (없으면 "").
JSON만 출력: {"checks": [{"option": "A", "judgement": "참|거짓", "reason": "한 문장, 근거 [n]"}], "verdict": "agree|disagree", "answer": "X", "missing": ""}
- reason은 보기마다 한 문장(60자 이내)으로 짧게 쓰라. 출력이 길면 잘려서 무효가 된다."""

JUDGE_SYSTEM = """You are the final judge for a multiple-choice question about the Ewha Womans University regulations (이화여자대학교 학칙).
You get the retrieved passages, a draft solution, and a verifier's critique that may disagree with it.
Re-check the disputed points directly against the passages (quote article labels and numbers), redo any calculation step by step, and decide.
Do not trust either side by default; the passages are the only authority.
Reason briefly in Korean, then finish with exactly one final line: [ANSWER]: (X)"""


# -----------------------------------------------------------------------------
def _unit(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)


class BM25:
    """Character-bigram BM25 (robust for Korean without a tokenizer)."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.toks = [self.tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = Counter(t for ts in self.toks for t in set(ts))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(ts) for ts in self.toks]

    @staticmethod
    def tok(text):
        s = re.sub(r"\s+", "", text)
        return [s[i:i + 2] for i in range(len(s) - 1)]

    def scores(self, query):
        q = set(self.tok(query))
        out = np.zeros(len(self.toks), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i])
            for t in q:
                if t in tf:
                    f = tf[t]
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return out


def split_question(prompt):
    """(stem, [option texts]) from 'QUESTIONn) ...\\n(A) ...'."""
    body = re.sub(r"^\s*QUESTION\s*\d+\)\s*", "", prompt)
    parts = re.split(r"(?:^|[\n ])[ \t]*\(([A-J])\)\s*", body)
    stem, opts = parts[0].strip(), []
    for i in range(1, len(parts) - 1, 2):
        opts.append(parts[i + 1].strip())
    return stem, opts


def skyline(cands):
    """Pareto frontier over (structure score, text score)."""
    keep = []
    for a, (ga, ta) in cands.items():
        dominated = any((gb >= ga and tb >= ta) and (gb > ga or tb > ta)
                        for b, (gb, tb) in cands.items() if b != a)
        if not dominated:
            keep.append(a)
    return keep


# -----------------------------------------------------------------------------
class BookRetriever:
    def __init__(self, index_dir=config.INDEX_DIR):
        P = lambda n: os.path.join(index_dir, n)  # noqa: E731
        data = json.load(open(P("tree.json"), encoding="utf-8"))
        self.tree, self.edges = data["nodes"], data["edges"]
        nv = np.load(P("node_vecs.npz"))
        self.ids = [str(i) for i in nv["ids"]]
        self.vecs = nv["vecs"]
        self.pos = {nid: i for i, nid in enumerate(self.ids)}
        self.bm25 = BM25([f"{self.tree[i]['title']} {self.tree[i]['text']}" for i in self.ids])
        self.nbrs = {}
        for a, b, rel in self.edges:
            self.nbrs.setdefault(a, []).append((b, rel))
            self.nbrs.setdefault(b, []).append((a, rel))
        self.adds_by_date, self.tables = {}, []
        for nid in self.ids:
            n = self.tree[nid]
            if n["kind"] == "addendum" and n.get("date"):
                self.adds_by_date.setdefault(n["date"], []).append(nid)
            if n["kind"] == "table":
                self.tables.append(nid)

    # ---- Formulator ----------------------------------------------------------
    def formulate(self, prompt, budget):
        raw = llm.chat([{"role": "system", "content": FORMULATOR_SYSTEM},
                        {"role": "user", "content": prompt}],
                       budget=budget, max_tokens=1024, json_mode=True)
        plan = llm.parse_json(raw) or {}
        qtype = plan.get("type") if plan.get("type") in ("single", "multi", "global") else "single"
        ents = [str(e) for e in plan.get("entities", []) if str(e).strip()][:8]
        subs = [str(s) for s in plan.get("sub_questions", []) if str(s).strip()][:4]
        focus = [f for f in plan.get("focus", []) if f in ("본칙", "부칙", "별표")]
        rws = [str(s) for s in plan.get("rewrites", []) if str(s).strip()][:3]
        hyde = str(plan.get("hypothetical") or "").strip()
        return {"type": qtype, "entities": ents, "sub_questions": subs, "focus": focus,
                "rewrites": rws, "hypothetical": hyde}

    # ---- rule filters --------------------------------------------------------
    def table_filter(self, text):
        """정원 as a mere condition (정원 외 / 정원의 결원) does not ask for the
        quota tables, and without any year only the current 별표 1 is used."""
        t = re.sub(r"(입학)?정원\s*(외|내|의\s*예외|예외|[의에이]?\s*결원)", "", text)
        if not re.search(r"별\s*표|정원", t):
            return []
        no = re.search(r"별\s*표\s*(\d)", t)
        years = set(re.findall(r"(\d{4})\s*학년도", t))
        out, seen1 = [], False
        for nid in self.tables:                    # 별표 1 versions: newest first
            n = self.tree[nid]
            if no and int(no.group(1)) != n["table_no"]:
                continue
            if n["table_no"] == 1:
                if years and not years & set(n.get("years", [])):
                    continue
                if not re.search(r"(19|20)\d\d", t) and seen1:
                    continue
                seen1 = True
            out.append(nid)
        return out

    def rule_filters(self, stem, options):
        forced, reasons = {}, []
        text_all = stem + "\n" + "\n".join(options)
        for a, b in REF_RE.findall(text_all):          # 제N조(의M) -> that article
            nid = "art" + a + (f"-{b}" if b else "")
            if nid in self.pos:
                forced[nid] = 1.0
                reasons.append(f"ref:{nid}")
        stem_dates = dates_in(stem) + [                # dates in the stem -> 부칙
            f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
            for y, m, d in re.findall(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일", stem)]
        for d in stem_dates:
            for nid in self.adds_by_date.get(d, []):
                forced[nid] = 1.0
                reasons.append(f"date:{d}->{nid}")
        for nid in self.table_filter(text_all):        # 별표
            forced[nid] = 0.8
            reasons.append(f"table:{nid}")
        return forced, reasons

    # ---- retrieval -----------------------------------------------------------
    def retrieve(self, prompt, budget):
        stem, options = split_question(prompt)
        plan = self.formulate(prompt, budget)
        extra = plan["rewrites"] + ([plan["hypothetical"]] if plan["hypothetical"] else [])
        forced, reasons = self.rule_filters(stem, options)

        # text score: option-aware dense + lexical
        queries = [stem] + [f"{stem}\n{o}" for o in options] + plan["sub_questions"] + extra
        # entities ride along in the same embedding request, exactly as in the runs
        # reported in README (only the query vectors are used)
        qv = _unit(llm.embed(queries + plan["entities"], config.EMBED_QUERY_MODEL))
        dense = (self.vecs @ qv[:len(queries)].T).max(1)
        lex = self.bm25.scores(stem + " " + " ".join(options + plan["entities"] + plan["rewrites"]))
        lex = lex / (lex.max() or 1.0)
        text = config.DENSE_WEIGHT * dense + (1 - config.DENSE_WEIGHT) * lex
        focus_kinds = {"본칙": "article", "부칙": "addendum", "별표": "table"}
        if plan["focus"]:
            boost = {focus_kinds[f] for f in plan["focus"]}
            text = text + np.array([config.FOCUS_BOOST if self.tree[i]["kind"] in boost else 0.0
                                    for i in self.ids], dtype=np.float32)

        # structure score: forced nodes and their structural neighbours
        graph = {}
        for nid in list(forced):
            for nb, _ in self.nbrs.get(nid, []):
                graph[nb] = max(graph.get(nb, 0.0), 0.5)
        for nid, w in forced.items():
            graph[nid] = max(graph.get(nid, 0.0), w)

        pool = set(forced) | {n for n in graph if n in self.pos}
        pool |= {self.ids[i] for i in np.argsort(-text)[:config.DENSE_POOL]}
        cands = {n: (graph.get(n, 0.0), float(text[self.pos[n]])) for n in pool}

        # Skyline ranking (+ forced nodes, + top text nodes up to MIN_CONTEXT_NODES)
        sky = skyline(cands)
        rank = lambda n: cands[n][0] * 0.5 + cands[n][1]  # noqa: E731
        chosen = list(dict.fromkeys(
            sorted(forced, key=rank, reverse=True) + sorted(sky, key=rank, reverse=True)))
        for n in sorted(cands, key=lambda n: cands[n][1], reverse=True):
            if len(chosen) >= config.MIN_CONTEXT_NODES:
                break
            if n not in chosen:
                chosen.append(n)
        for n in sorted(cands, key=rank, reverse=True):     # structural neighbours
            if len(chosen) >= config.MAX_CONTEXT_NODES:
                break
            if n not in chosen and cands[n][0] > 0:
                chosen.append(n)

        # effective-date questions: article -> the 부칙 that amended it
        if re.search(r"시행|부칙|개정|신설", stem):
            top_arts = [n for n in chosen if self.tree[n]["kind"] == "article"][:2]
            linked = {nb for a in top_arts for nb, rel in self.nbrs.get(a, [])
                      if rel == "amended_by"}
            linked = sorted(linked, key=lambda n: -float(text[self.pos[n]]))[:3]
            for n in linked:
                cands.setdefault(n, (max(graph.get(n, 0.0), 0.5), float(text[self.pos[n]])))
            chosen = list(dict.fromkeys(chosen[:config.MAX_CONTEXT_NODES - len(linked)]
                                        + linked + chosen))
            reasons += [f"amended_by:{n}" for n in linked]

        out, size = [], 0
        scale = 2 if plan["type"] == "global" else 1
        for n in chosen[:config.MAX_CONTEXT_NODES * scale]:
            t = self.tree[n]["text"]
            if out and size + len(t) > config.MAX_CONTEXT_CHARS * scale:
                continue
            out.append(n)
            size += len(t)
        out.sort(key=lambda n: self.pos[n])          # document order
        trace = {"plan": plan, "rules": reasons, "skyline": len(sky),
                 "nodes": [{"id": n, "graph": round(cands[n][0], 3),
                            "text": round(cands[n][1], 3)} for n in out]}
        return out, trace

    def render(self, nids):
        blocks = []
        for i, n in enumerate(nids, 1):
            node = self.tree[n]
            blocks.append(f"[{i}] {path_of(self.tree, n)} (p.{node['page']})\n{node['text']}")
        return "\n\n".join(blocks)

    def expand(self, nids, query):
        """Add the top nodes for a follow-up query (the Verifier's missing evidence)."""
        qv = _unit(llm.embed([query], config.EMBED_QUERY_MODEL))
        lex = self.bm25.scores(query)
        s = (config.DENSE_WEIGHT * (self.vecs @ qv[0])
             + (1 - config.DENSE_WEIGHT) * lex / (lex.max() or 1.0))
        added, size = [], 0
        for i in np.argsort(-s):
            n = self.ids[i]
            if n in nids or size + len(self.tree[n]["text"]) > config.EXPAND_MAX_CHARS:
                continue
            added.append(n)
            size += len(self.tree[n]["text"])
            if len(added) >= config.EXPAND_TOP_K:
                break
        return sorted(nids + added, key=lambda n: self.pos[n]), added


# -----------------------------------------------------------------------------
def _chat(system, user, budget, reasoning_effort=None):
    return llm.chat([{"role": "system", "content": system},
                     {"role": "user", "content": user}], budget=budget,
                    reasoning_effort=reasoning_effort)


def _verifier_letter(raw, v):
    """Answer letter from the Verifier JSON; regex fallback if the JSON was cut off."""
    letter = str(v.get("answer", "")).strip().strip("()").upper()[:1] if v else ""
    if not letter and raw:
        m = re.search(r'"answer"\s*:\s*"\(?([A-J])', raw)
        letter = m.group(1) if m else ""
    return letter


def answer(retriever, prompt, letters, budget):
    """Formulator -> retrieval -> Solver [-> Backup Solver] -> Verifier [-> Judge]."""
    nids, trace = retriever.retrieve(prompt, budget)
    q = f"Question:\n{prompt}\n\nValid options: {', '.join(letters)}"
    ctx = f"Retrieved passages:\n{retriever.render(nids)}\n\n{q}"

    draft = _chat(SOLVER_SYSTEM, ctx, budget, reasoning_effort=config.SOLVER_REASONING)
    if extract_letter(draft, letters) is None:
        # the reasoning-mode Solver can spend all 4096 tokens on reasoning and return
        # no answer; a Solver without reasoning writes the draft instead (+1 call)
        trace["backup_solver"] = True
        draft = _chat(SOLVER_SYSTEM, ctx, budget)
    d_letter = extract_letter(draft, letters)
    trace["draft"], trace["draft_letter"] = draft, d_letter

    raw_v = llm.chat([{"role": "system", "content": VERIFIER_SYSTEM},
                      {"role": "user", "content": f"{ctx}\n\n[풀이자의 답안]\n{draft}"}],
                     budget=budget, json_mode=True)
    v = llm.parse_json(raw_v) or {}
    v_letter = _verifier_letter(raw_v, v)
    missing = str(v.get("missing") or "").strip()
    trace["verifier"] = {"verdict": v.get("verdict"), "answer": v_letter, "missing": missing}
    if not v:
        trace["verifier_raw"] = raw_v
    if v_letter not in letters:
        return draft, trace                     # unusable critique -> keep the draft
    if v_letter == d_letter and v.get("verdict") != "disagree" and not missing:
        return draft, trace                     # Verifier agrees

    if missing:                                 # fetch the evidence it asked for
        nids, added = retriever.expand(nids, missing)
        trace["expanded"] = added
    critique = json.dumps({k: v.get(k) for k in ("checks", "verdict", "answer")},
                          ensure_ascii=False)
    final = _chat(JUDGE_SYSTEM,
                  f"Retrieved passages:\n{retriever.render(nids)}\n\n{q}\n\n"
                  f"[Draft solution]\n{draft}\n\n[Verifier critique]\n{critique}", budget)
    trace["judge"] = True
    # majority over (draft, Verifier, Judge); the Judge breaks ties
    j_letter = extract_letter(final, letters)
    votes = [x for x in (d_letter, v_letter, j_letter) if x]
    top = max(set(votes), key=lambda x: (votes.count(x), x == j_letter)) if votes else None
    trace["vote"] = {"draft": d_letter, "verifier": v_letter, "judge": j_letter, "final": top}
    if top and top != j_letter:
        final = final + f"\n\n(majority vote)\n[ANSWER]: ({top})"
    return final, trace
