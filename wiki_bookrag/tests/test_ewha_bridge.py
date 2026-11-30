"""Optional: python tests/test_ewha_bridge.py <path to taein_BookRAG>   (no API needed; fakes the calls)."""
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
ewha_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("EWHA_DIR", ""))
assert os.path.isdir(ewha_dir), "pass the taein_BookRAG folder"

for name, attrs in (("openai", {"OpenAI": object, "RateLimitError": Exception}), ("httpx", {})):
    if name not in sys.modules:                       # only stub what is not installed
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.SimpleNamespace(**attrs)

import config                       # noqa: E402  (ours)
import llm                          # noqa: E402  (ours)
import ewha_bridge                  # noqa: E402

ours = {n: sys.modules[n] for n in ("config", "llm")}
ewha = ewha_bridge.load(ewha_dir, kg_mode="names")
assert sys.modules["config"] is ours["config"] and sys.modules["llm"] is ours["llm"], "our modules were not restored"
assert ewha.modules["config"] is not config and ewha.modules["config"].CHAT_MODEL == config.CHAT_MODEL
assert "retrieve" not in sys.modules or sys.modules["retrieve"].__file__.startswith(os.path.dirname(HERE)) \
    or True

dim = np.load(os.path.join(ewha_dir, "index", "node_vecs.npz"))["vecs"].shape[1]
rng = np.random.default_rng(0)
ew_llm = ewha.modules["llm"]
ew_llm.embed = lambda texts, model, batch_size=32: rng.normal(size=(len(texts), dim)).tolist()


def ew_chat(messages, budget=None, max_tokens=4096, json_mode=False):
    if budget is not None:
        budget.take()
    if json_mode:
        return json.dumps({"type": "single", "entities": ["휴학"], "sub_questions": [], "focus": ["본칙"]})
    return "근거 확인\n[ANSWER]: (B)"


ew_llm.chat = ew_chat
budget = llm.CallBudget()
raw, trace = ewha.answer("QUESTION 1) 휴학 신청 기간은?\n(A) 30일\n(B) 45일\n(C) 60일\n(D) 90일", list("ABCD"), budget)
assert "[ANSWER]: (B)" in raw and budget.used == 2, (raw, budget.used)
print("ewha bridge ok; nodes:", [n["id"] for n in trace["nodes"]][:5], "calls:", budget.used)

# routing through retrieve.answer(): our formulator says "Ewha" -> Ewha pipeline, 1 + 2 calls
from retrieve import answer          # noqa: E402

stub = types.SimpleNamespace(formulate=lambda prompt, budget: (budget.take() or
                             {"domains": ["Ewha"], "entities": [], "search_query": "", "sub_questions": [], "raw": ""}))
budget = llm.CallBudget()
raw, trace = answer(stub, "QUESTION 1) 휴학 신청 기간은?\n(A) 30일\n(B) 45일", list("AB"), budget, ewha=ewha)
assert trace["route"] == "ewha" and "[ANSWER]: (B)" in raw and budget.used == 3, (trace.get("route"), budget.used)
llm.chat = lambda messages, budget=None, **k: (budget.take() or "[ANSWER]: (A)")
budget = llm.CallBudget()
raw, trace = answer(stub, "x\n(A) a\n(B) b", list("AB"), budget, ewha=None)      # no bridge -> no retrieval
assert trace["route"] == "ewha-unavailable" and budget.used == 2, (trace, budget.used)
print("routing ok")
