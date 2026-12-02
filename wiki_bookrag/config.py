"""Paths and hyper-parameters for the Wikipedia-KB BookRAG pipeline (MMLU-Pro style questions).

Layout produced by build_index.py (one sub-folder per domain):

    <INDEX_ROOT>/<domain>/tree.json        docs + chunks (doc -> heading path -> chunk)
                         /vecs.npy         chunk embeddings (float16, unit norm, row i == chunk i)
                         /lex.npz + lex_vocab.json   sparse BM25 (term x chunk)
                         /graph.json + title_vecs.npy  metadata graph (kg = meta)
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KB_DIR = os.environ.get("WIKI_KB_DIR", os.path.join(HERE, "wiki_kb"))          # collect_wiki_v2.py --out
INDEX_ROOT = os.environ.get("WIKI_INDEX_ROOT", os.path.join(HERE, "index", "full"))

# --- models (assignment: Solar Mini 4 for every LLM call) -------------------
CHAT_MODEL = "solar-mini4-260922"
EMBED_PASSAGE_MODEL = "solar-embedding-2-passage"
EMBED_QUERY_MODEL = "solar-embedding-2-query"
MAX_TOKENS = 4096                       # assignment upper bound
TEMPERATURE = 0
REASONING_EFFORT = "none"               # run.py --reasoning overrides; None = do not send the parameter
MAX_LLM_CALLS_PER_QUESTION = 5          # assignment limit (enforced by llm.CallBudget)

# --- API rate limits ------------------------------------------------------------------------------
# llm.py keeps calls under these numbers so a 429 storm never starts (chat and embeddings are limited
# separately). Chat: Upstage-AWS AI Initiative = 100 requests/min, 50,000 tokens/min.
# Embeddings: the Upstage docs list 100 RPM / 300,000 TPM for solar-embedding-2-*; if your account's
# embedding limit is lower, change the two EMBED_* numbers. Set a value to None to disable it.
RPM_LIMIT = 90
TPM_LIMIT = 45000
EMBED_RPM_LIMIT = 90
EMBED_TPM_LIMIT = 270000

# --- domains -------------------------------------------------------------------
DOMAINS = ["Law", "Psychology", "Business", "Philosophy", "History"]
# labels the formulator may output (wiki domains + routing labels)
LABELS = DOMAINS + ["Ewha", "Other"]
MAX_DOMAINS_PER_QUESTION = 2

# --- chunking (index time) -----------------------------------------------------
CHUNK_TARGET_CHARS = 1200    # sections are packed together up to ~this size
CHUNK_MAX_CHARS = 1800       # hard cap (long sections are split at paragraph/sentence)
CHUNK_MIN_CHARS = 250        # smaller pieces are merged into a neighbour
DROP_SECTIONS = {            # non-content top-level sections (compared lower-case)
    "see also", "references", "external links", "further reading", "notes",
    "bibliography", "sources", "citations", "footnotes", "works cited",
    "general references", "explanatory notes", "selected bibliography",
    "primary sources", "secondary sources", "footnotes and references",
}

# --- embedding (index time) ----------------------------------------------------
EMBED_BATCH = 16             # texts per embeddings request
EMBED_SHARD = 2048           # chunks per resumable shard
EMBED_WORKERS = 4
VEC_DTYPE = "float16"        # stored dtype (compute is done in float32, block-wise)

# --- lexical (BM25) ---------------------------------------------------------------
BM25_K1 = 1.2
BM25_B = 0.75

# --- metadata graph (kg = meta) ---------------------------------------------------
ENTITY_MATCH_SIM = 0.80      # query entity -> article title (cosine); tune on the dev set
ENTITY_MATCH_TOPK = 3
PPR_ALPHA = 0.85
PPR_ITERS = 30

# --- retrieval (query time) -------------------------------------------------------
DENSE_WEIGHT = 0.7           # text score = DENSE_WEIGHT * dense + (1 - DENSE_WEIGHT) * bm25
OPTION_AWARE = True          # also embed "stem + option" queries (max over queries)
DENSE_POOL = 20              # top-N text candidates per domain
GRAPH_POOL = 20              # top-N graph-supported candidates per domain
DOMAIN_PRIOR = 0.02          # text bonus for the first predicted domain when two are searched
GRAPH_RANK_WEIGHT = 0.15     # rank = GRAPH_RANK_WEIGHT * graph + text   (graph = article-level score)
MAX_CHUNKS_PER_DOC = 3       # diversity: at most this many chunks of one article in the context
ANSWER_STYLE = "default"     # "default" | "verify"  (verify: closed-book first, passages only to check)
OTHER_POLICY = "closed"      # question labelled Other / no valid domain: "closed" = no retrieval, "all" = search every domain
RAG_DOMAINS = None           # None = retrieval for every domain; e.g. ["Law"] = other domains answer closed-book
RAG_MAX_PROMPT_CHARS = 0     # >0: prompts longer than this skip retrieval (closed-book, 1 call)
RAG_MIN_SCORE = 0.0          # >0: if the best passage's text score is below this, answer closed-book
CONTEXT_NODES = 6            # passages given to the answer call (skyline first, then by rank)
MAX_CONTEXT_NODES = 8
MAX_CONTEXT_CHARS = 12000
