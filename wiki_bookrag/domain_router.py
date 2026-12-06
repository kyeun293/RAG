"""Domain router for wiki_bookrag  (place next to retrieve.py / llm.py / config.py)

  1) rule      : Hangul or 'ewha' / '이화' in the prompt            -> Ewha (no LLM call)
  2) LLM score : one Solar call returns a 0-100 score per domain (JSON)
  3) softmax   : p_k = exp(s_k / T) / sum_j exp(s_j / T)
  4) select    : walk domains by probability, stop once the cumulative
                 probability reaches tau, at most k_max domains

Everything returned is JSON-serializable so it can go straight into the run.py jsonl log.
"""
import re

import numpy as np

import llm

DOMAINS = ["Ewha", "Business", "History", "Law", "Philosophy", "Psychology"]   # 6-way, no "Other"

HANGUL = re.compile(r"[\u3131-\u318E\uAC00-\uD7A3]")
EWHA_KW = re.compile(r"\bewha\b|이화", re.IGNORECASE)   # word boundary: "somewhat" contains "ewha"

ROUTER_SYSTEM = """You are the domain router of a multiple-choice exam question answering system. Do NOT answer the question.
Score how likely the question belongs to each of these six domains:
- Ewha: questions about a ewha woman's university's academic regulations (credits, leave of absence, readmission, graduation requirements, enrollment, tuition, scholarships, academic procedures, etc.), including English translations of such questions (e.g. "According to the supplied regulations ...").
- Business: accounting, finance, economics, management, marketing, operations, business ethics and quantitative business problems (interest, NPV, costs, ratios, break-even, etc.).
- History: world, US and European history, primary-source passages and what they imply, archaeology and prehistory, and other historical topics.
- Law: legal rules, doctrines, statutes, constitutional/criminal/contract/tort/property/evidence/international law, court cases and bar-exam style fact patterns.
- Philosophy: ethics and metaethics, applied ethics, political philosophy (justice, duties of states or societies, rights), logic and fallacies, epistemology, metaphysics, what a named philosopher argues, world religions.
- Psychology: cognitive, developmental, social, clinical/abnormal, personality, learning, biological psychology, research methods, therapies, psychological testing and professional ethics of psychologists.
A question about duties, rights or justice in general is Philosophy, not Law, unless it asks about legal rules, statutes or cases.
Judge by the topic of the question, not by the answer options.
Rate EACH domain independently: how useful would reference material from that domain be for answering this question (0-100)?
Many questions draw on more than one field, so do not give 0 just because another domain is higher:
- the most relevant domain: 70-100
- the second most relevant domain: usually 15-60 (it may be lower, but give it a non-zero score unless it is clearly irrelevant)
- other domains that are somewhat related: 5-30; clearly unrelated domains: 0
Examples: a court case about a business contract -> Law 85, Business 40; a historical philosopher -> Philosophy 85, History 35;
a question about consumer decision making -> Business 70, Psychology 45; an ethics question about psychologists -> Psychology 80, Philosophy 30.
First name the most relevant domain in "best".
Output ONLY one JSON object: "best" is one domain name, and "scores" has an integer from 0 to 100 for every domain (replace each <score> with your number):
{"best": "<domain>", "scores": {"Ewha": <score>, "Business": <score>, "History": <score>, "Law": <score>, "Philosophy": <score>, "Psychology": <score>}}"""


# ------------------------------------------------------------------ rule
def rule_route(prompt):
    """Korean text, or the school name in any language -> Ewha. Otherwise None."""
    if HANGUL.search(prompt) or EWHA_KW.search(prompt):
        return "Ewha"
    return None


# ------------------------------------------------------------------ LLM scores
def _router_input(prompt, with_options=False, max_chars=3000):
    if with_options:
        return prompt[:max_chars]
    from retrieve import split_question          # lazy: only needed here
    stem, options = split_question(prompt)
    return (stem if options else prompt)[:max_chars]


def parse_scores(raw):
    """JSON text -> list of 6 floats (order of DOMAINS), or None if unusable."""
    d = llm.parse_json(raw)
    best = None
    if isinstance(d, dict) and isinstance(d.get("scores"), dict):
        best = str(d.get("best", "")).strip().lower()
        d = d["scores"]
    if not isinstance(d, dict):
        return None
    low = {str(k).strip().lower(): v for k, v in d.items()}
    vals, found = [], False
    for name in DOMAINS:
        try:
            vals.append(float(low[name.lower()]))
            found = True
        except (KeyError, TypeError, ValueError):
            vals.append(0.0)
    if found and sum(vals) <= 0 and best in [n.lower() for n in DOMAINS]:
        vals[[n.lower() for n in DOMAINS].index(best)] = 100.0   # all-zero scores: trust "best"
    return vals if found and sum(vals) > 0 else None


def get_scores(prompt, budget=None, retries=1, with_options=False):
    """-> (scores or None, raw). Every attempt is one counted LLM call when a budget is given."""
    text = _router_input(prompt, with_options)
    raw = ""
    for _ in range(retries + 1):
        if budget is not None and budget.left < 1:
            break
        raw = llm.chat([{"role": "system", "content": ROUTER_SYSTEM},
                        {"role": "user", "content": text}],
                       budget=budget, max_tokens=200, json_mode=True)
        scores = parse_scores(raw)
        if scores is not None:
            return scores, raw
    return None, raw


# ------------------------------------------------------------------ probability / selection
def softmax(scores, T=10.0):
    s = np.asarray(scores, dtype=float) / T
    s -= s.max()
    e = np.exp(s)
    return e / e.sum()


def select_domains(probs, k_max=3, tau=0.8):
    order = np.argsort(-np.asarray(probs))
    chosen, cum = [], 0.0
    for i in order[:k_max]:
        chosen.append(DOMAINS[int(i)])
        cum += float(probs[i])
        if cum >= tau:
            break
    return chosen


def decide(scores, T=10.0, tau=0.8, k_max=3):
    p = softmax(scores, T)
    return {"domains": select_domains(p, k_max, tau),
            "probs": {d: round(float(x), 4) for d, x in zip(DOMAINS, p)}}


# ------------------------------------------------------------------ one-call entry point for retrieve.py
def route(prompt, budget=None, T=10.0, tau=0.8, k_max=3, retries=1, with_options=False):
    rule = rule_route(prompt)
    if rule:
        return {"domains": [rule], "probs": {rule: 1.0}, "source": "rule", "raw": ""}
    scores, raw = get_scores(prompt, budget, retries, with_options)
    if scores is None:                            # caller should fall back to "search every domain"
        return {"domains": [], "probs": {}, "source": "parse_fail", "raw": raw}
    out = decide(scores, T, tau, k_max)
    out.update(source="llm", raw=raw)
    return out
