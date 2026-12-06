"""도메인 분류만 평가 (정답 선택 / 검색 없음).  wiki_bookrag 폴더에 domain_router.py와 같이 둔다.

  # 1) 처음 한 번: LLM 호출 + 캐시 저장 + 평가 (문항당 LLM 1콜)
  python domain_eval.py --input data/all_questions.csv

  # 2) 이후: 캐시만 사용해 T / tau / K 스윕 (LLM 호출 없음, 수 초)
  python domain_eval.py --input data/all_questions.csv --offline

입력 CSV: question_id(없으면 자동 생성), prompts, category(ewha/business/history/law/philosophy/psychology)
프롬프트(domain_router.ROUTER_SYSTEM)를 바꾸면 캐시 파일을 지우고 다시 돌릴 것.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import domain_router as dr

LOWER = [d.lower() for d in dr.DOMAINS]


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cache[o["qid"]] = o
    return cache


def fill_cache(df, ids, args):
    cache = load_cache(args.cache)
    todo = [i for i, q in enumerate(ids) if q not in cache]
    if not todo:
        return cache
    if args.offline:
        print(f"[warn] 캐시에 없는 문항 {len(todo)}개는 평가에서 제외됩니다.")
        return cache

    def work(i):
        prompt = str(df.iloc[i][args.text_col])
        rec = {"qid": ids[i], "rule": dr.rule_route(prompt), "scores": None, "raw": "", "error": None}
        if rec["rule"]:
            return rec
        try:
            rec["scores"], rec["raw"] = dr.get_scores(prompt, None, retries=1,
                                                      with_options=args.with_options)
        except Exception as exc:                                  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec

    with ThreadPoolExecutor(max(1, args.workers)) as ex, open(args.cache, "a", encoding="utf-8") as f:
        for k, rec in enumerate(ex.map(work, todo), 1):
            cache[rec["qid"]] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if k % 50 == 0:
                print(f"  {k}/{len(todo)} done", flush=True)
    return cache


def probs_of(rec, T):
    if rec["rule"]:
        p = np.zeros(len(dr.DOMAINS))
        p[dr.DOMAINS.index(rec["rule"])] = 1.0
        return p
    if rec["scores"] is None:
        return None
    return dr.softmax(rec["scores"], T)


def evaluate(recs, gold, T, tau, k_max):
    rows = []
    for rec in recs:
        p = probs_of(rec, T)
        g = gold[rec["qid"]]
        if p is None:
            rows.append(dict(qid=rec["qid"], gold=g, top1="-", chosen=[], hit=False,
                             rule=bool(rec["rule"]), cause="error" if rec["error"] else "parse_fail"))
            continue
        chosen = [d.lower() for d in dr.select_domains(p, k_max, tau)]
        rows.append(dict(qid=rec["qid"], gold=g, top1=LOWER[int(p.argmax())], chosen=chosen,
                         hit=g in chosen, rule=bool(rec["rule"]), cause=""))
    return pd.DataFrame(rows)


def topk_acc(recs, gold, T, k):
    hit = 0
    for rec in recs:
        p = probs_of(rec, T)
        if p is not None and gold[rec["qid"]] in [LOWER[j] for j in np.argsort(-p)[:k]]:
            hit += 1
    return hit / max(1, len(recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--text-col", default="prompts")
    ap.add_argument("--label-col", default="category")
    ap.add_argument("--cache", default="domain_scores.jsonl")
    ap.add_argument("--offline", action="store_true", help="LLM 호출 없이 캐시만 사용")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--with-options", action="store_true", help="선지까지 라우터에 입력 (기본: 문제 본문만)")
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--kmax", type=int, default=3)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    df = pd.read_csv(args.input, encoding="utf-8")
    ids = (df["question_id"].astype(str).tolist() if "question_id" in df.columns
           else [f"row-{i:05d}" for i in range(len(df))])
    gold = dict(zip(ids, df[args.label_col].astype(str).str.strip().str.lower()))

    cache = fill_cache(df, ids, args)
    recs = [cache[q] for q in ids if q in cache]
    n_rule = sum(bool(r["rule"]) for r in recs)
    n_err = sum(bool(r["error"]) for r in recs)
    n_pf = sum((not r["rule"]) and r["scores"] is None and not r["error"] for r in recs)
    print(f"\nn={len(recs)} | rule-routed={n_rule} | API error={n_err} | parse fail={n_pf}")

    fp = [r for r in recs if r["rule"] and gold[r["qid"]] != r["rule"].lower()]
    print(f"rule false positives (규칙이 ewha로 보냈는데 정답은 다른 도메인): {len(fp)}")

    print(f"\n[Top-K accuracy]  T={args.T}")
    for k in (1, 2, 3):
        print(f"  top-{k}: {topk_acc(recs, gold, args.T, k):.3f}")

    res = evaluate(recs, gold, args.T, args.tau, args.kmax)
    llm_only = res[~res.rule]
    print(f"\n[T={args.T}, tau={args.tau}, kmax={args.kmax}]")
    print(f"  hit rate (전체)              : {res.hit.mean():.3f}")
    print(f"  hit rate (규칙 제외, LLM만)  : {llm_only.hit.mean():.3f}   <- 실제 분류 성능")
    print(f"  avg #domains selected        : {res.chosen.apply(len).mean():.2f}")
    print("\n[Top-1 confusion matrix]")
    print(pd.crosstab(res.gold, res.top1).to_string())
    print(f"  top-1 accuracy: {(res.gold == res.top1).mean():.3f}")

    print("\n[Sweep]  hit(LLM만) / avg #domains")
    sweep = []
    for T in (5, 10, 20):
        for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
            r = evaluate(recs, gold, T, tau, args.kmax)
            sweep.append(dict(T=T, tau=tau, hit_llm=round(r[~r.rule].hit.mean(), 3),
                              avg_domains=round(r.chosen.apply(len).mean(), 2)))
    print(pd.DataFrame(sweep).to_string(index=False))

    bad = res[~res.hit].copy()
    bad["raw"] = bad.qid.map(lambda q: cache[q]["raw"][:200])
    bad["prompt"] = bad.qid.map(lambda q: str(df.iloc[ids.index(q)][args.text_col])[:150])
    bad.to_csv("domain_errors.csv", index=False, encoding="utf-8-sig")
    print(f"\n오답 {len(bad)}개 (raw 응답 포함) -> domain_errors.csv")


if __name__ == "__main__":
    main()
