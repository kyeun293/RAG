"""BookRAG + CRAG-style retrieval evaluator (1 LLM call per question, judge does not see the answer).

    python crag.py --retr logs/retr_hyde_tw_dev.jsonl --output logs/crag_hyde_tw_dev.jsonl

The evaluator (reasoning none, T=0, JSON) labels each passage of the retrieval `pool`
2 = states a fact / definition / rule / figure that decides between the options,
1 = on topic but does not decide, 0 = irrelevant (wording of ../mmlu_rag2/evidence.py BLIND_SYSTEM),
and copies the deciding sentences of each label-2 passage.
CRAG actions (Yan et al. 2024; no web search here, and the evaluator is the LLM, not a tuned T5):
  some passage labelled 2  -> "correct": context = knowledge strips = the copied sentences that are
                              found in the passage (whitespace / case normalized); a label-2 passage
                              with no verified sentence is kept whole
  none labelled 2          -> no context: the question is answered like G (B0 prompt)
Outputs
  <output>                   one line per question: labels, evidence, action
  <output stem>.strips.jsonl {question_id, retrieved} for the "correct" questions (refined strips)
  <output stem>.whole.jsonl  {question_id, retrieved} for the "correct" questions (label-2 passages whole)
  <output stem>.qids         ids of the "correct" questions
Calls per question with G: Formulator 1 + evaluator 1 + reasoning 2 + combined salvage <= 1 = 5.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_bookrag"))
import bookrag_config as cfg                    # noqa: E402
from build_index import _RETRY                  # noqa: E402  (mmlu_b1)

EVAL_SYSTEM = """You check retrieved passages for a multiple-choice exam question. You are given the question and numbered passages, but not the answer.
For each passage give one label:
2 = the passage states a specific fact, definition, rule or figure that would let an expert decide between the options (it points to one option or rules out the main competitors);
1 = the passage is on the same topic but would not decide between the options;
0 = irrelevant.
For every passage labelled 2, copy word for word the one to three sentences that carry the deciding information.
Do not answer the question. Output JSON only:
{"labels": [one integer per passage, in order], "evidence": {"<passage number>": ["copied sentence", ...]}}"""
EVAL_MAX_TOKENS = 1500

# v2 (12/06): with the list format, 68 of 500 outputs had a label count other than the number of
# passages (e.g. 7 or 10 labels) and were treated as "no label 2". One object per passage number instead;
# a passage without an entry counts as label 0.
EVAL_SYSTEM_KEYED = """You check retrieved passages for a multiple-choice exam question. You are given the question and numbered passages, but not the answer.
For each passage give one label:
2 = the passage states a specific fact, definition, rule or figure that would let an expert decide between the options (it points to one option or rules out the main competitors);
1 = the passage is on the same topic but would not decide between the options;
0 = irrelevant.
For every passage labelled 2, copy word for word the one to three sentences that carry the deciding information.
Do not answer the question. There are exactly {n} passages, numbered 1 to {n}. Output JSON only, with one entry per passage:
{{"passages": [{{"id": 1, "label": 0, "evidence": []}}, ...]}}"""


def chat_json(messages):
    for attempt in range(6):
        try:
            r = cfg.b1.base_llm.get_client().chat.completions.create(
                model=cfg.b1.CHAT_MODEL, messages=messages, temperature=0, max_tokens=EVAL_MAX_TOKENS,
                reasoning_effort="none", response_format={"type": "json_object"})
            return r.choices[0].message.content or "", r.choices[0].finish_reason, attempt + 1
        except _RETRY:
            if attempt == 5:
                raise
            time.sleep(min(60, 5 * 2 ** attempt) + random.random() * 3)


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def parse(raw, n):
    try:
        obj = json.loads(re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M))
    except json.JSONDecodeError:
        return None, {}
    labels = obj.get("labels") if isinstance(obj, dict) else None
    if not isinstance(labels, list) or len(labels) != n:
        return None, {}
    try:
        labels = [int(x) for x in labels]
    except (TypeError, ValueError):
        return None, {}
    ev = obj.get("evidence") if isinstance(obj.get("evidence"), dict) else {}
    return labels, {str(k): [str(x) for x in v] for k, v in ev.items() if isinstance(v, list)}


def parse_keyed(raw, n):
    try:
        obj = json.loads(re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M))
        items = obj["passages"]
        assert isinstance(items, list)
    except (json.JSONDecodeError, KeyError, TypeError, AssertionError):
        return None, {}, 0
    labels, ev, extra = [0] * n, {}, 0
    for it in items:
        try:
            i, lab = int(it["id"]), int(it["label"])
        except (KeyError, TypeError, ValueError):
            extra += 1
            continue
        if not 1 <= i <= n:
            extra += 1
            continue
        labels[i - 1] = lab
        if isinstance(it.get("evidence"), list):
            ev[str(i)] = [str(x) for x in it["evidence"]]
    return labels, ev, extra


def refine(passage_text, sentences):
    """Copied sentences found in the passage, in passage order; [] if none verifies."""
    body = norm(passage_text)
    found = []
    for s in sentences:
        ns = norm(s).strip(" .\"'")
        if len(ns) >= 15 and ns in body:
            found.append((body.index(ns), s.strip()))
    return [s for _, s in sorted(found)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retr", required=True, help="retrieve_plus.py log (uses `pool`)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keyed", action="store_true", help="v2 output format (one entry per passage number)")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"),
                     usecols=["question_id", "prompts"], dtype={"question_id": str})
    prompts = dict(zip(df["question_id"], df["prompts"].astype(str)))
    retr = [r for r in map(json.loads, open(args.retr, encoding="utf-8"))]
    assert all("error" not in r for r in retr)
    lock = threading.Lock()

    def work(r):
        pool = r["pool"]
        ctx = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(pool, 1))
        rec = {"question_id": r["question_id"], "llm_calls": 1, "n_pool": len(pool)}
        try:
            system = EVAL_SYSTEM_KEYED.format(n=len(pool)) if args.keyed else EVAL_SYSTEM
            raw, finish, attempts = chat_json([{"role": "system", "content": system},
                                               {"role": "user", "content": f"Question:\n{prompts[r['question_id']]}"
                                                                           f"\n\nPassages:\n{ctx}"}])
            if args.keyed:
                labels, ev, rec["ignored_entries"] = parse_keyed(raw, len(pool))
            else:
                labels, ev = parse(raw, len(pool))
            rec.update(raw=raw, finish_reason=finish, api_attempts=attempts, labels=labels, evidence=ev)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            labels, ev = None, {}
        strips, whole, n_whole_kept = [], [], 0
        for i, h in enumerate(pool, 1):
            if labels and labels[i - 1] == 2:
                whole.append(h)
                head, _, body = h["text"].partition("\n")
                found = refine(body, ev.get(str(i), []))
                if found:
                    strips.append(dict(h, text=head + "\n" + " ... ".join(found)))
                else:
                    strips.append(h)
                    n_whole_kept += 1
        rec.update(action="correct" if whole else "no_context", strips=strips, whole=whole,
                   n_unverified=n_whole_kept)
        with lock:
            print(f"{r['question_id']}: {labels} {rec['action']}" + (" ERROR" if "error" in rec else ""), flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        recs = list(ex.map(work, retr))
    stem = os.path.splitext(args.output)[0]
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    correct = [r for r in recs if r["action"] == "correct"]
    for kind in ("strips", "whole"):
        with open(f"{stem}.{kind}.jsonl", "w", encoding="utf-8") as f:
            for r in correct:
                f.write(json.dumps({"question_id": r["question_id"], "retrieved": r[kind]}, ensure_ascii=False) + "\n")
    with open(f"{stem}.qids", "w") as f:
        f.write("\n".join(r["question_id"] for r in correct) + "\n")
    n2 = [sum(x == 2 for x in r["labels"]) for r in correct]
    chars = lambda k: sum(len(h["text"]) for r in correct for h in r[k]) / max(1, len(correct))  # noqa: E731
    print(f"{len(recs)} questions; errors {sum('error' in r for r in recs)}; unparsed "
          f"{sum(r.get('labels') is None for r in recs)}; correct {len(correct)}, no_context {len(recs) - len(correct)}; "
          f"label-2 passages/q (correct) {sum(n2) / max(1, len(n2)):.2f}; label-2 kept whole (unverified quotes) "
          f"{sum(r['n_unverified'] for r in correct)}/{sum(n2)}; context chars strips {chars('strips'):.0f}, "
          f"whole {chars('whole'):.0f}")


if __name__ == "__main__":
    main()
