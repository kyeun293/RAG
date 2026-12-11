"""Route Ewha questions (decided by domain_router.rule_route) to the team's Ewha-regulation pipeline
without renaming anything in it.

    ewha = ewha_bridge.load("../base_taein/ewha_only_final")       # final pipeline (v3.1)
    raw, trace = ewha.answer(prompt, letters, budget)              # budget = our llm.CallBudget (shared)

Both code bases use the same flat module names (config, llm, retrieve, tree, utils, ...), so the Ewha
modules are imported in isolation: our modules are parked, the Ewha folder is imported, and our
modules are restored. The loaded Ewha objects keep working because they hold direct references to
their own modules. The call budget is shared (both CallBudget classes expose take() / left), so one
question never exceeds config.MAX_LLM_CALLS_PER_QUESTION in total.
"""
import importlib
import inspect
import os
import sys

_NAMES = ("config", "llm", "utils", "tree", "tables", "graph", "retrieve", "index", "run")


class EwhaPipeline:
    def __init__(self, retriever, answer_fn, modules):
        self.retriever, self._answer, self.modules = retriever, answer_fn, modules

    def answer(self, prompt, letters, budget):
        return self._answer(self.retriever, prompt, letters, budget)


def load(ewha_dir, kg_mode="names"):
    ewha_dir = os.path.abspath(ewha_dir)
    if not os.environ.get("UPSTAGE_API_KEY"):          # same key as ours, so no extra .env is needed
        import llm as our_llm
        os.environ["UPSTAGE_API_KEY"] = our_llm.api_key()
    parked = {n: sys.modules.pop(n) for n in _NAMES if n in sys.modules}
    sys.path.insert(0, ewha_dir)
    try:
        ew_retrieve = importlib.import_module("retrieve")
        params = inspect.signature(ew_retrieve.BookRetriever).parameters
        retriever = (ew_retrieve.BookRetriever(kg_mode=kg_mode) if "kg_mode" in params   # taein_BookRAG
                     else ew_retrieve.BookRetriever())                                     # ewha_only_final
    finally:
        sys.path.remove(ewha_dir)
        ewha_modules = {n: sys.modules.pop(n) for n in _NAMES if n in sys.modules}
        sys.modules.update(parked)
    return EwhaPipeline(retriever, ew_retrieve.answer, ewha_modules)
