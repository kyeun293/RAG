# MMLU-Pro BookRAG (textbooks 45 + Wikipedia)

MMLU-Pro only. Same knowledge text as B1 (`../mmlu_b1/`); only indexing and retrieval differ.
Design follows BookRAG (tree index + entity links; query-time Formulator, tree/graph reasoning,
Skyline ranking) and borrows ideas from yeeun's `openstax_BookRAG` (branch yeeun, commit `d5a7244`).
No code is imported from that branch. Shared parts are imported from `../mmlu_b1/` (source hashes,
PDF header rules, embedding with retry, prompt, parsing) and `../mmlu_rag2/` (answer generation,
salvage, analysis).

- dev/test split `../mmlu_improved/splits/split.csv`. **Everything below is dev 500. Test has not been used.**
- Status (12/06): v1 and v2 run on dev. **No final system chosen.**

## 1. Results (dev 500)

Paired comparisons: exact McNemar on the same 500 questions ("+a/−b" = questions only the
compared run / only the reference gets right).

### 1.1 Reasoning none, 3-vote (T=1.0): retrieval v1

Same answer setting as the dev B1-TW vote (attempt 1). Calls per question: Formulator 1 + answers 3 = 4.

| run | acc | vs B0 vote 67.2% | vs B1-TW vote 63.8% |
|---|---:|---|---|
| BookRAG-T (textbooks) | 61.2% | −6.0%p, +28/−58, p=0.002 | −2.6%p, +39/−52, p=0.21 |
| BookRAG-TW (textbooks + wiki) | 60.6% | −6.6%p, +30/−63, p=0.001 | −3.2%p, +38/−54, p=0.12 |

T vs TW: −0.6%p, +45/−48, p=0.84.

| field | B0 vote | B1-TW vote | BookRAG-T | BookRAG-TW |
|---|---:|---:|---:|---:|
| business (101) | 83.2 | 79.2 | 76.2 | 73.3 |
| history (96) | 58.3 | 50.0 | 53.1 | 55.2 |
| law (101) | 56.4 | 56.4 | 48.5 | 43.6 |
| philosophy (101) | 63.4 | 61.4 | 55.4 | 57.4 |
| psychology (101) | 74.3 | 71.3 | 72.3 | 73.3 |

Field differences with p<0.05: TW vs B0 vote, law −12.9%p (p=0.024), business −9.9%p (p=0.013);
TW vs B1-TW vote, law −12.9%p (p=0.019).

### 1.2 G with BookRAG-TW context: v1 and v2

G = 3 reasoning-low samples (T=1.0) + one combined salvage call (reasoning none) for questions with
a truncated sample, counted once in the vote ("all-one" in `../mmlu_rag2/analyze.py`). The retrieved
passages are in both the reasoning and the salvage calls. Calls per question: Formulator 1 + 3 +
salvage ≤1 = at most 5 (mean 4.58–4.59).

| run | acc | vs G no retrieval 74.6% | vs G rerun 76.0% | truncated samples | q with all 3 truncated |
|---|---:|---|---|---:|---:|
| G, no retrieval (`../mmlu_rag2`) | 74.6 / 76.0% | – | – | 693 / 1500 | 170 |
| BookRAG-TW v1 + G | 70.2% | −4.4%p, +27/−49, p=0.015 | −5.8%p, +21/−50, p=0.001 | 730 | 192 |
| BookRAG-TW v2 + G | 70.8% | −3.8%p, +25/−44, p=0.029 | −5.2%p, +22/−48, p=0.003 | 709 | 179 |

v2 vs v1: +0.6%p, +28/−25, p=0.78. v1 vs HyDE-in-reasoning G (73.4%): −3.2%p, p=0.056.

| field | G no retrieval (first / rerun) | v1 + G | v2 + G |
|---|---:|---:|---:|
| business (101) | 89.1 / 88.1 | 85.1 | 88.1 |
| history (96) | 69.8 / 68.8 | 64.6 | 61.5 |
| law (101) | 63.4 / 69.3 | 56.4 | 61.4 |
| philosophy (101) | 72.3 / 73.3 | 64.4 | 63.4 |
| psychology (101) | 78.2 / 80.2 | 80.2 | 79.2 |

Field differences with p<0.05: philosophy v1 vs G first −7.9%p (p=0.039); v2 vs G first −8.9%p
(p=0.035), vs rerun −9.9%p (p=0.021); law v1 vs G rerun −12.9%p (p=0.011).

### 1.3 Retrieval statistics

| | v1 T | v1 TW | v2 TW |
|---|---:|---:|---:|
| chunks / question | 6.00 | 6.00 | 3.00 |
| context chars (mean) | 6,717 | 6,219 | 2,985 |
| chunk share textbooks / wiki | 100 / 0% | 53 / 47% | 59 / 41% |
| skyline size, mean (share of questions with 1) | 1.1 (91%) | 1.18 (83%) | median 4 (2%) |
| skyline chunks in context / question | 1.1 | 1.18 | 2.54 |
| chunks with entity-graph score in context / question | 0.76 | 0.65 | 0.45 |

Formulator: unparsed 0 of 500; domain null for 24–27 questions. Entities matched per question
(v1 TW): mean 8.5.

### 1.4 Errors and limits

- Errors: retrieval 0; answers 0, except one v1 TW none-vote sample (HTTP 429 after retries; that
  question voted on 2 samples). Salvage 0.
- Unparsed answer samples (none vote): T 12/1500, TW 7/1500; truncated (none) 2/1500 each.
- v2 reuses v1's Formulator outputs (`run_retrieve.py --plans-from`), so v1 and v2 differ only in
  retrieval after the Formulator.
- The 13-question check of the original plan was replaced by a smoke test on a 4,096-chunk test index.
- v2 was not run with the none vote.

## 2. Judgment (tentative, not verified)

- Neither answer setting nor either retrieval version gained from BookRAG passages on dev. This
  matches the earlier retrieval variants in `../mmlu_rag2/` (no gain over the matching run without
  retrieval).
- v1 tested mostly "Formulator queries + dense/BM25 + section score", since the skyline and graph
  barely acted. v2 made them act (skyline size 4, most context from the skyline) with no change in
  accuracy, so the result does not seem to hinge on those parts.
- v2 cut context to under half, yet truncation stayed above the no-retrieval run. Context length
  alone does not seem to explain the loss.
- With G, philosophy and history lose most; history also lost with passages in B1 and in attempt 2.
  Topic-matching passages without the deciding fact may pull the answer away (qualitative
  impression from the B1 History analysis, not checked for BookRAG).
- Differences between v1 and v2, and between T and TW, are within run-to-run variation
  (the salvage step alone varies by about 1.5%p).

## 3. Design

### 3.1 Tree (`tree_extract.py`)

Headings come from the structure the sources already have:

| source | headings |
|---|---|
| OpenStax (24) | book TOC + h tags in each page |
| PDF with outline | outline bookmarks, placed on the page by title (numbering stripped as a second key; blank titles skipped) |
| PDF without outline: L05, L08 | font size / bold rules (`bookrag_config.FONT_HEADINGS`) |
| Manifold, Quarto, XHTML | file order and labels + h tags |
| Wikipedia | `==` heading lines |

The joined section texts equal the B1 document text exactly for every document (checked in `main()`):
textbooks 48 documents → 31,163 sections; wiki 22,068 → 365,504. Headings that could not be found on
their line were placed at page start: L05 2, L08 3, PS05 1, PH02 3.

### 3.2 Index (`build_tree_index.py`, `build_aux.py`)

- Leaf sections, split at line / sentence boundaries to at most 1,200 chars; sections under 200 chars
  are merged into the next. Textbooks 76,504 chunks (median 1,017 chars), wiki 514,594 (median 808).
- Embedded text: breadcrumb "Doc title > path" + newline + chunk (`solar-embedding-2-passage`, dim 1024).
- BM25 (k1 1.2, b 0.75) over breadcrumb + chunk; English stop words removed.
- Entity links, built without an LLM: OpenStax `<span data-type="term">` → first chunk of the book with
  the term and the glossary chunk with it (17,268 keys); wiki title without "(...)" → article's
  first chunk (21,196 keys). PDF and web textbooks have no entity markup and no links.
- Sizes: `index/textbooks` 406 MB, `index/wiki` 2.6 GB, `data/` 511 MB (git-ignored).
  Embedding wall time: textbooks about 1 h, wiki about 5 h.

### 3.3 Retrieval (`bookrag_retriever.py`, `run_retrieve.py`)

1. Formulator: 1 LLM call (reasoning none, T=0, max_tokens 512, JSON): domain, up to 6 concepts,
   up to 3 queries. Does not answer.
2. Text score over all chunks of the chosen KBs: dense = 0.5 × sim(full prompt) + 0.5 × max sim over
   (prompt, queries, concepts joined); text = 0.75 × minmax(dense) + 0.25 × minmax(BM25 of stem,
   options, concepts, queries); +0.04 for chunks of the predicted domain.
3. Tree: leaf-section score = best chunk + 0.3 × mean of its top-3 chunks within the top 400.
   Candidates: top 40 chunks by text, all chunks of the best 8 sections, top 20 by graph score.
4. Graph: entities matched as Formulator concepts (1.0), multi-word entities in the options (0.8) or
   stem (0.6) → linked chunks, section neighbours at half weight, ×0.7 outside the predicted domain.
5. Skyline over (structure, text), then fill by 0.4 × structure + text.

| setting | v1 (commit `a2cffa7`) | v2 |
|---|---|---|
| structure score | max(section score incl. the chunk itself, graph) | max(section score from the section's other chunks, graph) |
| one-word entities in options | yes (0.4) | no |
| context | ≤6 chunks, ≤7,000 chars | ≤3 chunks, ≤3,000 chars |

Answer generation reuses `../mmlu_rag2/run_gen.py` (`--hits-from`, B1 prompt format) and
`salvage.py --combined`.

## 4. Known issues

- L08: 16 pt "Check Your Understanding" headings become parents of the following sections
  (breadcrumb path only; text unaffected).
- Unparsed answers such as "[ANSWER]: A" (no parentheses) follow the existing parser.

## 5. Files and reproduction

| file | role |
|---|---|
| `bookrag_config.py` | settings |
| `tree_extract.py --kb textbooks|wiki` | sections + equality check against B1 text |
| `build_tree_index.py --kb ...` | chunks + embeddings (resumable shards) |
| `build_aux.py --kb ...` | BM25 + entity links |
| `run_retrieve.py --kbs ... --split dev --output ... [--plans-from LOG]` | Formulator + retrieval log |
| `logs/run_overnight.sh` | index builds → v1 T / TW retrieval → none vote |
| `logs/run_g_tw_dev.sh`, `logs/run_g_tw_v2_dev.sh` | v1 / v2 TW retrieval → G |

Each run writes `*.meta.json` with the git commit and settings. Results: `results/*.csv`;
logs: `logs/*.jsonl`. Paired tests: `../mmlu_b1/compare.py` (none vote, with a gold file restricted
to dev questions) and the all-one vote of `../mmlu_rag2/analyze.py` for G.
