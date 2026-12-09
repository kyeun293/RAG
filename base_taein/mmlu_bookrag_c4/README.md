# MMLU-Pro BookRAG: fixed front call + 4 agent calls

MMLU-Pro only. Each question gets at most 5 LLM calls (retrieval and embedding not counted):

- **1 fixed front call**: domain classification + query rewriting (`front.py`). It is a temporary
  stand-in, to be replaced by a teammate's version in the final system, and is kept fixed while the
  agent calls are designed.
- **4 agent calls**: the part being designed here.

- dev/test split `../mmlu_improved/splits/split.csv`. Test is not used until the final report.
- Status (12/08): front call fixed (v5, section 1.4). No agent design yet.
- Imported, not modified: `../mmlu_bookrag/` (retrieval, `run_retrieve.py --plans-from`),
  `../mmlu_bookrag_plus/`, `../mmlu_rag2/` (generation, salvage, analysis, D1 judge `evidence.py`),
  `../mmlu_b1/` (LLM client, statistics).

## 1. Front call (domain + query rewriting)

### 1.1 Output

Same plan format as the BookRAG Formulator (`../mmlu_bookrag/bookrag_retriever.py`), so BookRAG
retrieval reads it unchanged: `{"domain": law|psychology|business|philosophy|history,
"concepts": [...], "queries": [...]}`. Ewha (school regulation) questions are out of scope here.

### 1.2 Acceptance criteria (set 12/08 before any run)

The goal is a usable temporary component, not the best one. It is accepted when all hold on dev 500:

| | criterion | why |
|---|---|---|
| C1 | 1 LLM call per question, 0 API errors after retries, unusable output (JSON fails or domain not one of the 5) ≤ 1% (5 q) | the 4 agent calls must be able to rely on a plan |
| C2 | domain accuracy ≥ 90% overall and ≥ 80% in every category (gold `category`, evaluation only) | domain may be used for routing / filtering; the current Formulator gives 85.2%, philosophy 51.5% |
| C3a | every usable plan has ≥ 1 query; no query names an option letter or states an answer | queries are for retrieval, not for answering |
| C3b | D1 evidence rate (dev 150, BookRAG-TW v2 retrieval, `evidence.py`) not lower than a same-session rejudging of the current Formulator's retrieval by ≥ 5%p, and not significantly lower (paired, p < 0.05) | query rewriting must not make retrieval worse; the judge itself moved 7%p on a rerun |

Baseline measured from existing logs (no new call): current Formulator (v1 = v2 prompt,
`../mmlu_bookrag/logs/retr_bookrag_tw_dev.jsonl`): domain 85.2% (history 89.6, psychology 94.1,
philosophy 51.5, law 99.0, business 92.1); unusable 24 (JSON failures 0; domain "logic" 19, other
words 5). Philosophy misses by MMLU source: formal_logic 21/23, logical_fallacies 12/18,
world_religions 8/8, moral_disputes 7/28, philosophy 1/24.

### 1.3 Prompt versions tried (dev 500, `logs/run_front.sh <version>`, `front_eval.py`)

All: solar-mini4, reasoning none, T=0, max_tokens 512, JSON mode, 1 call per question, 0 leaking
queries. Prompts are kept in `front.py` (`FRONT_SYSTEMS`). T=0 is not deterministic, so the candidate
versions were run twice.

| version | change | unusable | domain | lowest category | C1 / C2 |
|---|---|---:|---:|---|---|
| current Formulator | (BookRAG v1/v2 prompt, existing log) | 24 | 85.2% | philosophy 51.5% | fail / fail |
| v1 | short domain definitions | 24 | 86.0% | philosophy 56.4% | fail / fail |
| v2 | "exactly one of the five, else the closest"; logic and religions spelled out | 17 | 86.6% | philosophy 57.4% | fail / fail |
| v3 | v2 with `domain` written last (after concepts, queries) | 11 | 89.8% | philosophy 76.2% | fail / fail |
| v4 | v3 + symbolic logic examples (PL / predicate logic, truth tables, validity) | 10 | 91.0% | philosophy 82.2% | fail / pass |
| v3m | v3 outputs parsed again with the sub-field map (no new call) | 3 | 91.2% | philosophy 82.2% | pass / pass |
| v4m | v4 outputs parsed again with the sub-field map (no new call) | 3 | 92.2% | psychology 87.1% | pass / pass |
| v4m rerun | same prompt and map, second run | 6 | 92.2% | philosophy, psychology 88.1% | fail / pass |
| **v5** run 1 | v4 + psychology "its biological bases (brain, genes, hormones, health)", history "human evolution", "at most 6 distinct" concepts; with the map | 4 | 92.0% | philosophy 85.1% | pass / pass |
| **v5** run 2 | same | 2 | 92.0% | philosophy 84.2% | pass / pass |

v4m rerun: 1 plan without a query (C3a fail). Its unusable outputs were "biology" / "health" for
psychology questions and 2 law outputs cut off at 512 tokens by a repeating concept list
("holdover holdover ..."); v5 targets both. v5 run 1 / run 2 first had 2 / 1 rate-limit errors (429
after 6 attempts, because the D1 judge was running at the same time); those questions were called again
with `--resume` (1 call each), giving 0 errors.

Sub-field map (`front.SUBFIELDS`, added after seeing the v3/v4 outputs): a domain word outside the five is
mapped only when it names a sub-field written in the prompt's domain definitions (e.g. "logic",
"religion" → philosophy, "archaeology" → history); other words ("biology", "health") stay unusable and
the plan is used without a domain. The prompt and the map were both fitted on dev 500.

v4m misses (source → predicted): stemez-Psychology → business 6, world_religions → history 5,
moral_disputes → law 5, high_school_us_history → law 4, professional_psychology → business 3, others ≤ 2.

### 1.4 C3b and the fixed version

D1 on the fixed dev 150 sample (`../mmlu_rag2/evidence.py` unchanged, judge sees the gold answer,
analysis only), BookRAG-TW v2 retrieval (`../mmlu_bookrag/run_retrieve.py --plans-from`, unchanged).
Control = the current Formulator's v2 retrieval (`../mmlu_bookrag/logs/retr_bookrag_tw_v2_dev.jsonl`)
judged again on 12/08. `d1_compare.py`; paired = questions labelled in both logs.

| plans | D1 | paired vs control | C3b |
|---|---:|---|---|
| control rejudged 12/08 | 45.7% (n=138) | – | – |
| control, earlier judging (12/06) | 49.0% (n=145) | 49.3 vs 45.6%, +11/−6, p=0.33 | – |
| v4m | 47.9% (n=142) | 48.9 vs 45.1%, +17/−12, p=0.46 | pass |
| v5 run 1 | 43.5% (n=138) | 44.3 vs 45.8%, +14/−16, p=0.86 | pass |

**Fixed (12/08): v5** (`FRONT_VERSION = "v5"`, with the sub-field map). It is the only version that met
C1–C3a in two runs, and it met C3b. Plans for the agent-call experiments: `logs/front_v5_run1_dev.jsonl`;
its retrieval: `logs/retr_front_v5_tw_dev.jsonl` (3 chunks / ~3.0k chars per question; textbooks 60%,
wiki 40%). Versions tried: 5 prompts (v1–v5) + the sub-field map.

Note: in `logs/retr_front_*_tw_dev.meta.json` the `formulator` entry is not the prompt that made
the plans: `../mmlu_bookrag/run_retrieve.py` (not modified) always records the old Formulator prompt,
even with `--plans-from`. The plans used and their prompt are in the `--plans-from` log
(`logs/front_*_dev.jsonl`) and its `.meta.json`.

Scripts: `logs/run_front.sh`, `logs/run_front2.sh`, `logs/run_front_c3b.sh`, `logs/run_front_v5_c3b.sh`.
