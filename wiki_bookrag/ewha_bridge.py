"""Optional: route questions that the formulator labels "Ewha" to the original Ewha-regulation
BookRAG code (taein_BookRAG) without renaming anything in it.

Both code bases use the same flat module names (config, llm, retrieve, graph, tree, utils), so
the Ewha modules are imported in isolation: our modules are parked, the Ewha folder is imported,
and our modules are restored. The loaded Ewha objects keep working because they hold direct
references to their own modules.

    ewha = ewha_bridge.load("../taein_BookRAG", kg_mode="names")
    raw, trace = ewha.answer(prompt, letters, budget)   # budget = our llm.CallBudget (shared)
"""
import importlib
import os
import sys

_NAMES = ("config", "llm", "utils", "tree", "graph", "retrieve", "index", "run")


class EwhaPipeline:
    def __init__(self, retriever, answer_fn, modules):
        self.retriever, self._answer, self.modules = retriever, answer_fn, modules

    def answer(self, prompt, letters, budget):
        return self._answer(self.retriever, prompt, letters, budget)


def load(ewha_dir, kg_mode="names"):
    ewha_dir = os.path.abspath(ewha_dir)
    parked = {n: sys.modules.pop(n) for n in _NAMES if n in sys.modules}
    sys.path.insert(0, ewha_dir)
    try:
        ew_retrieve = importlib.import_module("retrieve")
        retriever = ew_retrieve.BookRetriever(kg_mode=kg_mode)
    finally:
        sys.path.remove(ewha_dir)
        ewha_modules = {n: sys.modules.pop(n) for n in _NAMES if n in sys.modules}
        sys.modules.update(parked)
    return EwhaPipeline(retriever, ew_retrieve.answer, ewha_modules)
