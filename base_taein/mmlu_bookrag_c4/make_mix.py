"""Build the reasoning-sample mixes of README 3.4 from the low and minimal G logs. No API call.

    python make_mix.py   -> logs/mix_<name>_dev.jsonl (same record format as ../mmlu_rag2/run_gen.py logs)

The front v5 domain (logs/front_v5_run1_dev.jsonl) selects the mix for D1 / D2; gold and category are copied
through for the comparison scripts only.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.join(os.path.dirname(HERE), "mmlu_rag2", "logs")


def load(name):
    return {r["question_id"]: r for r in map(json.loads, open(os.path.join(R2, name), encoding="utf-8"))}


def cut(s):
    return s["finish_reason"] == "length"


def main():
    low, mini = load("g_re-low_vote_t10_dev.jsonl"), load("g_re-minimal_vote_t10_dev.jsonl")
    dom = {r["question_id"]: r["plan"]["domain"]
           for r in map(json.loads, open(os.path.join(HERE, "logs", "front_v5_run1_dev.jsonl"), encoding="utf-8"))}
    L = lambda q, i: dict(low[q]["samples"][i], effort="low")          # noqa: E731
    M = lambda q, i: dict(mini[q]["samples"][i], effort="minimal")     # noqa: E731
    m1 = lambda q: [L(q, 0), L(q, 1), M(q, 0)]                         # noqa: E731
    g = lambda q: [L(q, 0), L(q, 1), L(q, 2)]                          # noqa: E731
    mixes = {
        "M1": m1,
        "M2": lambda q: [L(q, 0), M(q, 0), M(q, 1)],
        "S1": lambda q: [L(q, 0), M(q, 0), M(q, 1)] if cut(L(q, 0)) else g(q),
        "S2": lambda q: [L(q, 0), L(q, 1), M(q, 0) if cut(L(q, 0)) and cut(L(q, 1)) else L(q, 2)],
        "D1": lambda q: m1(q) if dom[q] == "law" else g(q),
        "D2": lambda q: m1(q) if dom[q] in ("law", "history", "philosophy") else g(q),
    }
    for name, fn in mixes.items():
        path = os.path.join(HERE, "logs", f"mix_{name}_dev.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for q, rec in low.items():
                r = {k: v for k, v in rec.items() if k not in ("samples", "letter", "correct")}
                r["samples"], r["reasoning_effort"], r["mix"] = fn(q), "mixed", name
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, path)


if __name__ == "__main__":
    main()
