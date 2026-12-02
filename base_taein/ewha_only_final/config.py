"""Paths and hyper-parameters (final Ewha pipeline, = experiment version v3.1)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(HERE, "..", "..", "ewha.pdf")   # shared course file
INDEX_DIR = os.path.join(HERE, "index")

# --- models (assignment: Solar Mini 4 for every LLM call) -------------------
CHAT_MODEL = "solar-mini4-260922"
EMBED_PASSAGE_MODEL = "solar-embedding-2-passage"
EMBED_QUERY_MODEL = "solar-embedding-2-query"
MAX_TOKENS = 4096                  # assignment upper bound (reasoning tokens included)
TEMPERATURE = 0
REASONING_EFFORT = "none"          # default for every call except the Solver
SOLVER_REASONING = "high"          # the Solver uses Solar's reasoning mode
MAX_LLM_CALLS_PER_QUESTION = 5     # assignment limit (enforced by llm.CallBudget)

# --- document layout ---------------------------------------------------------
TABLE_PAGES = range(39, 55)        # appendix tables (별표); rebuilt by tables.py

# --- retrieval -----------------------------------------------------------------
DENSE_POOL = 20                    # always add the top-N text-score nodes as candidates
MIN_CONTEXT_NODES = 4
MAX_CONTEXT_NODES = 12
MAX_CONTEXT_CHARS = 14000
DENSE_WEIGHT = 0.7                 # text score = 0.7 dense + 0.3 BM25
FOCUS_BOOST = 0.03                 # node kind the Formulator points to
EXPAND_TOP_K = 3                   # Verifier "missing" evidence: extra nodes
EXPAND_MAX_CHARS = 6000
