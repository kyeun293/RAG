"""MMLU-Pro B1 (Naive RAG) settings.

Everything except the prompt follows base_taein's Ewha B1 (run.py --mode rag,
retriever.py, llm.py). The prompt follows yeeun's MMLU B0 (openstax_BookRAG,
--mode llm) plus one sentence about the retrieved passages, so that B0 and B1
differ only in the presence of context.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)            # base_taein/
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)               # after this folder, so local names win

# Shared base_taein modules (not modified): model names, chat(), chunk_fixed(), parsing.
import llm as base_llm                      # noqa: E402
from retriever import chunk_fixed           # noqa: E402,F401

CHAT_MODEL = base_llm.CHAT_MODEL                    # solar-mini4-260922
EMBED_PASSAGE_MODEL = base_llm.EMBED_PASSAGE_MODEL  # solar-embedding-2-passage
EMBED_QUERY_MODEL = base_llm.EMBED_QUERY_MODEL      # solar-embedding-2-query
MAX_TOKENS = base_llm.MAX_TOKENS                    # 4096
TEMPERATURE = base_llm.TEMPERATURE                  # 0
REASONING_EFFORT = base_llm.REASONING_EFFORT        # "none"

# --- chunking / retrieval (base_taein retriever.py defaults) -----------------
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5
EMBED_BATCH = 32            # same batch size as base_taein llm.embed()

# --- corpus locations (override with CLI flags) ------------------------------
# Additional 21 textbooks: corpus root with manifest.json and raw/.
CORPUS_DIR = os.environ.get("B1_CORPUS_DIR", "/home/airlab/nlp_rag_project/corpus")
# OpenStax 24: folder with the Drive files openstax-<slug>.json + openstax-manifest.json.
OPENSTAX_DIR = os.environ.get("B1_OPENSTAX_DIR", "/home/airlab/nlp_rag_project/corpus/openstax/raw")
# Wikipedia: yunseo branch wiki_bookrag/wiki_kb_full (commit 0e819a2).
WIKI_DIR = os.environ.get("B1_WIKI_DIR", os.path.join(BASE_DIR, "..", "wiki_bookrag", "wiki_kb_full"))

DATA_DIR = os.path.join(HERE, "data")       # extracted documents (docs_<kb>.jsonl)
INDEX_DIR = os.path.join(HERE, "index")     # chunks + vectors per KB
KBS = ("textbooks", "wiki")

# Mandatory exclusions (PROJECT_CONTEXT §5).
EXCLUDED_BOOKS = {"L09"}                    # rights: never read, index or send to an API
# Cover pages (0-based page indices) excluded for rights reasons. Page 1 is assumed to
# be the cover; `extract.py` prints page 1 of these files so this can be checked.
COVER_PAGES = {
    "raw/law/L03_Torts_Vol1.pdf": [0],
    "raw/law/L03_Torts_Vol2.pdf": [0],
    "raw/law/L04_Criminal_Law_2e.pdf": [0],
    "raw/law/L05_Criminal_Procedure.pdf": [0],
    "raw/law/L08_Liberty_Equality_Due_Process_3e.pdf": [0],
}

# --- prompt --------------------------------------------------------------------
# Verbatim copy of LLM_ONLY_SYSTEM in yeeun branch
# base_taein/openstax_BookRAG/retrieve.py (commit d5a7244), used for MMLU B0.
LLM_ONLY_SYSTEM = """You are an expert answering a multiple-choice exam question.
- For calculations, write out each step.
- Compare the options carefully and eliminate wrong ones.
Reason concisely, then finish with exactly one final line: [ANSWER]: (X)"""
# yeeun ANSWER_SYSTEM's passage sentence with "textbook" removed.
PASSAGE_SENTENCE = ("Retrieved passages are given as background; they may be incomplete or "
                    "only partly relevant. Use them when they apply, otherwise rely on your "
                    "own expert knowledge.")
SYSTEM_B1 = LLM_ONLY_SYSTEM + "\n" + PASSAGE_SENTENCE
