"""Retrieval-quality evaluation of the query rewriting (formulator) — no answer calls.

  py retrieval_eval.py --input dev300.csv --style base --log logs/rq_base.jsonl
  py retrieval_eval.py --input dev300.csv --style rich --log logs/rq_rich.jsonl
  py retrieval_eval.py --input dev300.csv --report logs/rq_base.jsonl logs/rq_rich.jsonl

Per question: formulator (1 call, the pipeline's own settings) -> retrieval -> the passages the
answer call would get. Gold answers are used ONLY to score the passages, never as a retrieval source.

  A. gold-option support (no LLM): share of the option's content words found in the passages;
     "gold top" = the correct option is covered at least as well as every distractor
  B. LLM judge (1 extra call per question, evaluation only): given question, correct answer and
     passages -> 2 = passages directly support the correct answer, 1 = relevant background, 0 = off-topic
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config
import llm
from retrieve import WikiRetriever, split_question

STOP = set("""a an the of to in on for and or but with by from as at is are was were be been being this that these
those it its which who whom what when where why how not no can could would should may might must will shall do does did
has have had than then there their they them he she his her we our you your i me my all any each other such only also
into over under about after before between more most less least very same both either neither""".split())

JUDGE_SYSTEM = """You grade retrieved encyclopedia passages for a multiple-choice question. You are told the correct answer.
Score how useful the passages are for reaching THAT answer:
2 = the passages contain a fact, rule, definition or theory that directly supports the correct answer or rules out the main distractors
1 = the passages are on the right topic and give helpful background, but do not settle the question
0 = the passages are off-topic or useless for this question
Output ONLY JSON: {"score": 0|1|2}"""


def words(t):
    return {w for w in re.findall(r"[a-z][a-z0-9'-]+|\d+(?:\.\d+)?", t.lower()) if w not in STOP and len(w) > 2}


def support(options, context):
    cw = words(context)
    out = []
    for o in options:
        w = words(o)
        out.append(len(w & cw) / len(w) if w else 0.0)
    return out


def run(args):
    config.FORMULATOR_STYLE = args.style
    config.KB_SOURCES = args.kb
    plans = {}
    if args.plans_from:                      # reuse logged formulator plans (same queries, 0 formulator calls)
        with open(args.plans_from, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                if "plan" in o and not o.get("error"):
                    p = {k: (v if v is not None else ([] if k != "hypothetical" else "")) for k, v in o["plan"].items()}
                    p.setdefault("option_entities", [])
                    p["domains"] = o.get("domains", [])
                    plans[o["qid"]] = p
    df = pd.read_csv(args.input, encoding="utf-8")
    df["qid"] = df["question_id"].astype(str)
    done = {}
    if os.path.exists(args.log):
        with open(args.log, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                    done[o["qid"]] = o
                except json.JSONDecodeError:
                    pass
    todo = df[~df["qid"].isin(done)]
    print(f"style={args.style} reasoning={config.FORMULATOR_REASONING}: {len(done)} cached, {len(todo)} to run", flush=True)
    retriever, lock = WikiRetriever(), threading.Lock()
    letters = "ABCDEFGHIJ"

    def work(row):
        prompt = str(row.prompts)
        stem, options = split_question(prompt)
        gold = letters.index(str(row.answers).strip().strip("()"))
        rec = {"qid": row.qid, "gold_domain": str(row.category).lower()}
        try:
            budget = llm.CallBudget()
            t0 = time.time()
            plan = dict(plans[row.qid]) if row.qid in plans else retriever.formulate(prompt, budget)
            rec["formulate_sec"] = round(time.time() - t0, 2)
            plan["domains"] = [d for d in plan["domains"] if d != "Ewha"]
            t0 = time.time()
            picks, plan, trace = retriever.retrieve(prompt, budget, "llm", plan=plan)
            rec["retrieve_sec"] = round(time.time() - t0, 2)
            ctx = retriever.render(picks)
            sup = support(options, ctx)
            rec.update(domains=plan["domains"], calls=budget.used,
                       plan={k: plan.get(k) for k in ("search_query", "entities", "sub_questions",
                                                       "rewrites", "hypothetical", "option_entities", "needs_retrieval")},
                       needs_retrieval=plan.get("needs_retrieval", True),
                       titles=[n["title"] for n in trace["nodes"]], n_passages=len(picks),
                       n_tb=sum(1 for n in trace["nodes"] if str(n["domain"]).startswith("TB:")),
                       gold_support=sup[gold] if gold < len(sup) else 0.0,
                       distractor_support=float(np.mean([s for i, s in enumerate(sup) if i != gold])) if len(sup) > 1 else 0.0,
                       gold_top=bool(gold < len(sup) and sup[gold] >= max(sup)))
            if args.judge:
                user = (f"Question:\n{prompt}\n\nCorrect answer: ({letters[gold]}) {options[gold] if gold < len(options) else ''}"
                        f"\n\nRetrieved passages:\n{ctx or '(none)'}")
                raw = llm.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                               max_tokens=64, json_mode=True, reasoning="none")
                j = llm.parse_json(raw) or {}
                try:
                    rec["judge"] = int(j.get("score"))
                except (TypeError, ValueError):
                    rec["judge"] = None
        except Exception as e:                                   # noqa: BLE001
            rec["error"] = str(e)[:300]
        with lock, open(args.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[row.qid] = rec
            if len(done) % 50 == 0:
                print(f"  {len(done)}/{len(df)}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo.itertuples()))


def report(paths):
    rows, per = [], {}
    for p in paths:
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        ok = [r for r in recs if "error" not in r]
        js = [r["judge"] for r in ok if r.get("judge") is not None]
        name = os.path.splitext(os.path.basename(p))[0]
        rows.append(dict(run=name, n=len(ok), errors=len(recs) - len(ok),
                         gold_support=np.mean([r["gold_support"] for r in ok]),
                         margin=np.mean([r["gold_support"] - r["distractor_support"] for r in ok]),
                         gold_top=np.mean([r["gold_top"] for r in ok]),
                         judge_mean=np.mean(js) if js else np.nan,
                         judge_2=np.mean([j == 2 for j in js]) if js else np.nan,
                         judge_0=np.mean([j == 0 for j in js]) if js else np.nan,
                         formulate_sec=np.mean([r["formulate_sec"] for r in ok]),
                         retrieve_sec=np.mean([r["retrieve_sec"] for r in ok]),
                         calls_max=max(r["calls"] for r in ok)))
        s = pd.DataFrame([(r["gold_domain"], r.get("judge")) for r in ok], columns=["d", "j"])
        per[name] = s.groupby("d")["j"].mean()
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\n[LLM judge mean by domain]")
    print(pd.DataFrame(per).round(3).to_string())
    if len(paths) == 2:
        a = {json.loads(l)["qid"]: json.loads(l) for l in open(paths[0], encoding="utf-8")}
        b = {json.loads(l)["qid"]: json.loads(l) for l in open(paths[1], encoding="utf-8")}
        common = [q for q in a if q in b and a[q].get("judge") is not None and b[q].get("judge") is not None]
        up = sum(b[q]["judge"] > a[q]["judge"] for q in common)
        dn = sum(b[q]["judge"] < a[q]["judge"] for q in common)
        print(f"\n[judge per question, 2nd vs 1st] better {up} / worse {dn} / same {len(common) - up - dn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="dev300.csv")
    ap.add_argument("--style", default="base", choices=["base", "rich", "rich2", "rich_dom"])
    ap.add_argument("--log", default=None)
    ap.add_argument("--kb", default="wiki", choices=["wiki", "wiki+tb", "tb"])
    ap.add_argument("--plans-from", default=None, help="jsonl log whose formulator plans are reused")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--judge", type=int, default=1)
    ap.add_argument("--report", nargs="*", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.report:
        report(args.report)
    else:
        args.log = args.log or f"logs/rq_{args.style}.jsonl"
        run(args)
        report([args.log])


if __name__ == "__main__":
    main()
