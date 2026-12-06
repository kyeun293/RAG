"""MMLU-Pro BookRAG settings (textbooks 45 + Wikipedia, same sources as B1).

Design follows BookRAG (tree index + entity links, query-time Formulator / tree-aware ranking /
Skyline) and borrows ideas from yeeun's openstax_BookRAG (branch yeeun, commit d5a7244); no code
is imported from that branch. Shared parts come from mmlu_b1 (source hashes, PDF running-header
rules, embedding with retry, prompt, parsing) so that the knowledge text is the same as in B1 and
only the indexing / retrieval method differs.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B1_DIR = os.path.join(os.path.dirname(HERE), "mmlu_b1")
if B1_DIR not in sys.path:
    sys.path.append(B1_DIR)

import config as b1                         # noqa: E402  mmlu_b1/config.py (not modified)

DATA_DIR = os.path.join(HERE, "data")       # sections_<kb>.jsonl (git-ignored)
INDEX_DIR = os.path.join(HERE, "index")     # chunks + vectors per KB (git-ignored)
KBS = b1.KBS                                # ("textbooks", "wiki")

# --- tree ---------------------------------------------------------------------
# PDFs without a usable outline: headings from font size / bold (pymupdf spans).
# Each rule: (level, min_size, max_size, bold_required); first matching rule wins.
# Measured on the files (12/05): L05 headings are bold 12 pt (body 12 pt regular; 14 pt only
# in the table of contents), chapters are "Chapter N" lines. L08: 26.7 pt chapter titles,
# 16 pt parts, 15 / 14.2 pt case names and sub-parts, body 10 pt.
FONT_HEADINGS = {
    "raw/law/L05_Criminal_Procedure.pdf": [(2, 11.5, 12.5, True)],
    "raw/law/L08_Liberty_Equality_Due_Process_3e.pdf": [(1, 20.0, 99.0, False), (2, 15.5, 17.0, False),
                                                       (3, 14.1, 15.2, False)],
}
FONT_CHAPTER_RE = r"^Chapter \d+$"          # L05: such a heading starts level 1
FONT_SKIP_RE = r"\.{6,}"                    # table-of-contents lines (dot leaders)

# --- chunks (retrieval units = tree leaves) -----------------------------------
CHUNK_MAX_CHARS = 1200      # a section longer than this is split at line / sentence boundaries
SECTION_MIN_CHARS = 200     # a section with less body text is merged into the next one

# --- retrieval (bookrag_retriever.py); values follow yeeun's openstax_BookRAG config where it has one,
# context size is smaller (yeeun: 4-8 chunks, 12,000 chars) -------------------------------------
TEXT_DENSE_WEIGHT = 0.75    # text score = 0.75 x minmax(dense) + 0.25 x minmax(BM25)
DOMAIN_BOOST = 0.04         # Selector: chunks of the Formulator's domain
TREE_TOP = 400              # top chunks used to score leaf sections
SECTION_POOL = 8            # all chunks of the best sections become candidates
DENSE_POOL = 40             # best chunks by text score become candidates
GRAPH_POOL = 20             # best chunks by entity-graph score become candidates
STRUCTURE_WEIGHT = 0.4      # final rank = 0.4 x structure + text
MAX_CHUNKS = 3              # context: at most 3 chunks ... (v1, commit a2cffa7: 6 chunks / 7,000 chars,
MAX_CHARS = 3000            # ... and 3,000 characters    which made more reasoning samples hit 4096 tokens)
