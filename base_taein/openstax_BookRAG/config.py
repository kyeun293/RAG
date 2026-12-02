"""Paths and hyper-parameters for BookRAG over OpenStax textbooks (MMLU-Pro domains)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "data", "raw")        # downloaded book JSON (git-ignored)
INDEX_DIR = os.path.join(HERE, "index")            # built index (git-ignored)

# --- models (assignment: Solar Mini 4 for every LLM call) -------------------
CHAT_MODEL = "solar-mini4-260922"
EMBED_PASSAGE_MODEL = "solar-embedding-2-passage"
EMBED_QUERY_MODEL = "solar-embedding-2-query"
MAX_TOKENS = 4096
TEMPERATURE = 0
REASONING_EFFORT = "none"
MAX_LLM_CALLS_PER_QUESTION = 5

# --- knowledge base: live English OpenStax books related to the 5 domains ------
# domain tags are used by the Selector (Formulator predicts the domain).
BOOKS = {
    "Psychology 2e": "psychology",
    "Introduction to Behavioral Neuroscience": "psychology",
    "Lifespan Development": "psychology",
    "Introduction to Sociology 3e": "psychology",
    "Introduction to Anthropology": "history",
    "Introduction to Philosophy": "philosophy",
    "U.S. History": "history",
    "World History, Volume 1: to 1500": "history",
    "World History, Volume 2: from 1400": "history",
    "American Government 4e": "law",
    "Introduction to Political Science": "law",
    "Business Law I Essentials 2e": "law",
    "Introduction to Intellectual Property": "law",
    "Business Ethics": "business",
    "Introduction to Business 2e": "business",
    "Principles of Management": "business",
    "Organizational Behavior": "business",
    "Principles of Marketing": "business",
    "Entrepreneurship": "business",
    "Principles of Accounting, Volume 1: Financial Accounting": "business",
    "Principles of Accounting, Volume 2: Managerial Accounting": "business",
    "Principles of Finance 2e": "business",
    "Principles of Economics 3e": "business",
    "Introductory Business Statistics 2e": "business",
}
DOMAINS = ("law", "psychology", "business", "philosophy", "history")

# end-of-chapter / front-matter pages that are exercises or bibliographies
SKIP_PAGE_RE = (r"^(preface|index|references?|bibliography|further reading|suggested resources|"
                r"endnotes|answer key|assessments?|review questions|critical thinking questions|"
                r"personal application questions|questions? for (discussion|review)|"
                r"(multiple choice|short answer|exercises?|problems?|homework|practice)"
                r"( questions| exercises| problems)?|thought provokers|"
                r"(questions|exercises|problems) set [ab]|chapter review|"
                r"application questions|video activity|interactive exercises)$")

# --- tree / chunking ----------------------------------------------------------
CHUNK_MAX_CHARS = 2400       # leaf (subsection) larger than this is split by paragraph
CHUNK_MIN_CHARS = 200        # tiny subsections are merged with the next sibling

# --- retrieval -------------------------------------------------------------------
DENSE_POOL = 40              # top-N leaves by hybrid text score
SECTION_POOL = 8             # top sections (tree reasoning) whose leaves become candidates
DOMAIN_BOOST = 0.04          # Selector: books in the predicted domain
MIN_CONTEXT_NODES = 4
MAX_CONTEXT_NODES = 8
MAX_CONTEXT_CHARS = 12000

# --- term graph (terms.py) + question-type routing ------------------------------
TERM_MATCH_SIM = 0.82        # concept embedding -> term embedding floor
TERM_POOL = 20               # add the top-N graph-scored chunks as candidates
PASSAGE_RE = r"refers to the following information"   # source-excerpt questions -> closed-book
