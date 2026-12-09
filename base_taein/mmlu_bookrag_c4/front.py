"""Front call: domain classification + query rewriting, 1 LLM call per question (fixed, temporary).

    python front.py --split dev --version v4 --output logs/front_v4_dev.jsonl

Writes one line per question: {question_id, llm_calls, plan, formulator_raw, api_attempts, seconds}.
The plan has the BookRAG Formulator format, so the log can be passed to
../mmlu_bookrag/run_retrieve.py --plans-from. Questions only: answers / categories are never read here.
Model call: ../mmlu_bookrag/bookrag_retriever.chat_json (solar-mini4, reasoning none, T=0, JSON mode;
retries only on rate-limit / connection / 5xx errors).
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "mmlu_bookrag"))

from bookrag_retriever import DOMAINS, chat_json  # noqa: E402  (not modified)

SPLIT_CSV = os.path.join(os.path.dirname(HERE), "mmlu_improved", "splits", "split.csv")

_HEAD = """You prepare retrieval for a multiple-choice exam question. Do NOT answer it. Output JSON only:
"""
_FIELDS_DOMAIN_FIRST = """{"domain": "law" | "psychology" | "business" | "philosophy" | "history",
 "concepts": [up to 6 key terms, theories, people, cases or events an index would list],
 "queries": [up to 3 short search queries for the passages needed to decide between the options]}
"""
_FIELDS_DOMAIN_LAST = """{"concepts": [up to 6 key terms, theories, people, cases or events an index would list],
 "queries": [up to 3 short search queries for the passages needed to decide between the options],
 "domain": "law" | "psychology" | "business" | "philosophy" | "history"}
"""
_DOMAINS_V1 = """Domains:
- law: legal rules, doctrines, statutes, court cases, bar-exam fact patterns.
- psychology: mind and behavior, research methods, therapy, testing, ethics of psychologists.
- business: management, marketing, accounting, finance, economics, business calculations, business ethics.
- philosophy: philosophers and their arguments, ethics and moral questions, formal logic, logical fallacies, world religions.
- history: past events and periods, historical sources, archaeology, prehistory.
"""
_DOMAINS_V2 = """"domain" is exactly one of the five words above; if the topic is another field, choose the closest of the five.
- law: legal rules, doctrines, statutes, court cases, bar-exam fact patterns.
- psychology: mind and behavior, research methods, therapy, testing, ethics of psychologists.
- business: management, marketing, accounting, finance, economics, business calculations, business ethics.
- philosophy: philosophers and their arguments, ethics and moral questions, symbolic logic and argument validity, logical fallacies, world religions and sacred texts.
- history: past events and periods, historical sources, archaeology, prehistory.
"""
_DOMAINS_V4 = _DOMAINS_V2.replace("symbolic logic and argument validity",
                                  "symbolic logic (PL / predicate logic translations, truth tables, validity)")
_FIELDS_DOMAIN_LAST_V5 = _FIELDS_DOMAIN_LAST.replace("up to 6 key terms", "at most 6 distinct key terms")
_DOMAINS_V5 = (_DOMAINS_V4
               .replace("mind and behavior,", "mind and behavior, its biological bases (brain, genes, hormones, health),")
               .replace("archaeology, prehistory.", "archaeology, prehistory and human evolution."))
_TAIL = "Queries must not name an option letter or say which option is correct."

# prompt versions tried on dev (README 1.3); the last one is the default
FRONT_SYSTEMS = {
    "v1": _HEAD + _FIELDS_DOMAIN_FIRST + _DOMAINS_V1 + _TAIL,
    "v2": _HEAD + _FIELDS_DOMAIN_FIRST + _DOMAINS_V2 + _TAIL,
    "v3": _HEAD + _FIELDS_DOMAIN_LAST + _DOMAINS_V2 + _TAIL,
    "v4": _HEAD + _FIELDS_DOMAIN_LAST + _DOMAINS_V4 + _TAIL,
    "v5": _HEAD + _FIELDS_DOMAIN_LAST_V5 + _DOMAINS_V5 + _TAIL,
}
FRONT_VERSION = "v5"
FRONT_SYSTEM = FRONT_SYSTEMS[FRONT_VERSION]


# A domain word outside the five is mapped only when it names a sub-field listed in the domain
# definitions of the prompt (added 12/08 after v3/v4: "logic", "religion"); anything else stays None.
SUBFIELDS = {"logic": "philosophy", "fallacies": "philosophy", "ethics": "philosophy", "religion": "philosophy",
             "religions": "philosophy", "archaeology": "history", "prehistory": "history",
             "economics": "business", "finance": "business", "accounting": "business",
             "marketing": "business", "management": "business"}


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
    domain = str(plan.get("domain", "")).strip().lower()
    domain = SUBFIELDS.get(domain, domain)
    return {"domain": domain if domain in DOMAINS else None,
            "concepts": [str(c).strip() for c in as_list(plan.get("concepts")) if str(c).strip()][:6],
            "queries": [str(q).strip() for q in as_list(plan.get("queries")) if str(q).strip()][:3],
            "parsed": bool(plan)}


def front(prompt, system=FRONT_SYSTEM):
    raw, attempts = chat_json([{"role": "system", "content": system},
                               {"role": "user", "content": prompt[:6000]}])
    return parse_plan(raw), raw, attempts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(os.path.dirname(HERE), "data", "mmlu_pro_subset.csv"))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--version", choices=sorted(FRONT_SYSTEMS), default=FRONT_VERSION)
    ap.add_argument("--resume", action="store_true", help="keep finished lines, call again only for errors")
    ap.add_argument("--reparse", default=None, help="no API call: parse the raw outputs of this log again")
    args = ap.parse_args()
    if args.reparse:
        with open(args.reparse, encoding="utf-8") as f, open(args.output, "w", encoding="utf-8") as out:
            for r in map(json.loads, f):
                if "error" not in r:
                    r["plan"] = parse_plan(r["formulator_raw"])
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        return
    system = FRONT_SYSTEMS[args.version]

    df = pd.read_csv(args.input, encoding="utf-8", usecols=lambda c: c in ("question_id", "prompts"))
    if "question_id" not in df.columns:
        df["question_id"] = [f"row-{i:04d}" for i in range(1, len(df) + 1)]
    df["question_id"] = df["question_id"].astype(str)
    if args.split != "all":
        split = pd.read_csv(SPLIT_CSV, dtype=str)
        keep = set(split.loc[split["split"] == args.split, "question_id"])
        df = df[df["question_id"].isin(keep)].reset_index(drop=True)
        assert len(df) == len(keep)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "args": vars(args), "rows": len(df),
            "system": system, "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "model_call": "bookrag_retriever.chat_json (reasoning none, T=0, max_tokens 512, JSON mode)"}
    with open(os.path.splitext(args.output)[0] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    done = {}
    if args.resume and os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as f:
            done = {r["question_id"]: r for r in map(json.loads, f) if "error" not in r}
    lock = threading.Lock()
    out = open(args.output, "w", encoding="utf-8")
    for r in done.values():
        out.write(json.dumps(r, ensure_ascii=False) + "\n")

    def work(item):
        qid, prompt = item
        if qid in done:
            return done[qid]
        t0 = time.time()
        rec = {"question_id": qid, "llm_calls": 1}
        try:
            plan, raw, attempts = front(prompt, system)
            rec.update(plan=plan, formulator_raw=raw, api_attempts=attempts)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = round(time.time() - t0, 2)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
        return rec

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        recs = list(pool.map(work, zip(df["question_id"], df["prompts"].astype(str))))
    out.close()
    print(f"{len(recs)} questions; errors {sum('error' in r for r in recs)}; "
          f"no domain {sum(r.get('plan', {}).get('domain') is None for r in recs)}")


if __name__ == "__main__":
    main()
