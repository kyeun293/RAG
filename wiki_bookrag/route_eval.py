"""Routing-only evaluation with the final pipeline settings (no answer calls).

Per question, exactly what retrieve.answer() does before answering:
  rule (Hangul / the word "ewha" / 이화) -> Ewha, no LLM call
  otherwise formulator (1 call) -> its domains, "Ewha" dropped (EWHA_BY_RULE), at most MAX_DOMAINS_PER_QUESTION

  py route_eval.py --input all_questions.csv --log logs/route_all.jsonl
Re-running resumes from --log.
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import config
import domain_router as dr
import llm
from retrieve import EMPTY_PLAN, WikiRetriever

WIKI = [d.lower() for d in config.DOMAINS]


def route_one(retriever, prompt):
    if config.EWHA_BY_RULE and dr.rule_route(prompt) == "Ewha":
        return {**EMPTY_PLAN, "domains": ["Ewha"]}, "rule", 0
    budget = llm.CallBudget()
    plan = retriever.formulate(prompt, budget)
    if config.EWHA_BY_RULE:
        plan["domains"] = [d for d in plan["domains"] if d != "Ewha"]
    plan.pop("raw", None)
    plan.pop("formulator_call", None)
    return plan, "formulator", budget.used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="all_questions.csv")
    ap.add_argument("--log", default="logs/route_all.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--formulator-reasoning", default=None, help="none | low | medium | high (default: config)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.formulator_reasoning:
        config.FORMULATOR_REASONING = args.formulator_reasoning
    print(f"formulator reasoning: {config.FORMULATOR_REASONING}")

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
    print(f"{len(done)} cached, {len(todo)} to route", flush=True)

    retriever, lock = WikiRetriever(), threading.Lock()

    def work(row):
        try:
            plan, by, calls = route_one(retriever, str(row.prompts))
            rec = {"qid": row.qid, "by": by, "domains": plan["domains"], "calls": calls}
        except Exception as e:                                   # noqa: BLE001
            rec = {"qid": row.qid, "by": "error", "domains": [], "calls": 0, "error": str(e)[:200]}
        with lock, open(args.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[row.qid] = rec
            if len(done) % 200 == 0:
                print(f"  {len(done)}/{len(df)}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo.itertuples()))

    # ---------------------------------------------------------------- report
    df["gold"] = df["category"].str.lower()
    df["domains"] = df["qid"].map(lambda q: [d.lower() for d in done[q]["domains"]])
    df["by"] = df["qid"].map(lambda q: done[q]["by"])
    df["pred_ewha"] = df["domains"].map(lambda d: d[:1] == ["ewha"])
    is_e = df["gold"] == "ewha"
    print(f"\nerrors: {(df['by'] == 'error').sum()}")

    print("\n[1] Ewha vs MMLU")
    print(f"  Ewha  -> Ewha : {(is_e & df.pred_ewha).sum()} / {is_e.sum()}")
    print(f"  MMLU  -> Ewha : {(~is_e & df.pred_ewha).sum()} / {(~is_e).sum()}")
    acc = (df.pred_ewha == is_e).mean()
    print(f"  accuracy      : {acc:.4f}")

    m = df[~is_e].copy()
    m["top1"] = m["domains"].map(lambda d: d[0] if d else "(none)")
    m["hit1"] = m["top1"] == m["gold"]
    m["searched"] = [g in d for g, d in zip(m["gold"], m["domains"])]
    m["n"] = m["domains"].map(len)
    print(f"\n[2] MMLU domain classification (n={len(m)})")
    print(f"  top-1 accuracy            : {m.hit1.mean():.4f}")
    print(f"  gold domain searched (<=2): {m.searched.mean():.4f}   avg #domains {m.n.mean():.2f}")
    print(f"  no domain (closed-book)   : {(m.n == 0).sum()}")
    print("\n  per domain:")
    print(m.groupby("gold").agg(n=("hit1", "size"), top1=("hit1", "mean"), searched=("searched", "mean"))
          .round(3).to_string())
    print("\n  confusion (gold rows x predicted top-1):")
    print(pd.crosstab(m["gold"], m["top1"]).to_string())


if __name__ == "__main__":
    main()
