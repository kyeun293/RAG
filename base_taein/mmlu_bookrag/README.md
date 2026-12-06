# MMLU-Pro BookRAG (textbooks 45 + Wikipedia)

MMLU-Pro only. Same knowledge text as B1 (`../mmlu_b1/`); only indexing and retrieval differ.
Design follows BookRAG (tree index + entity links; query-time Formulator, tree/graph reasoning,
Skyline ranking) and borrows ideas from yeeun's `openstax_BookRAG` (branch yeeun, commit `d5a7244`).
No code is imported from that branch. Shared parts are imported from `../mmlu_b1/` (source hashes,
PDF header rules, embedding with retry, prompt, parsing) and `../mmlu_rag2/` (answer generation,
salvage, analysis).

- dev/test split `../mmlu_improved/splits/split.csv`. **Everything below is dev 500. Test has not been used.**
- Status (12/06): v1 and v2 run on dev. **No final system chosen.**

## 0. 전처리 결과 사용법 (팀원용)

BookRAG의 전처리 결과(트리, 엔티티 그래프, 청크·임베딩, BM25)를 가져다 쓸 때 읽는 절이다.
1절부터는 wiseji의 실험 기록이고, 그 안의 검색·답변 설정은 wiseji의 설계다(최종 시스템은 정해지지 않았다).

### 0.1 받기

- Drive `NLP_RAG_Project/kb/mmlu_bookrag_v2_preprocessed/`(3.5GB)의 `index/`, `data/`를 이 폴더(`base_taein/mmlu_bookrag/`)에
  그대로 둔다. 받은 폴더에서 `sha256sum -c SHA256SUMS`로 확인한다. git에는 없다(gitignore).
- `index/`를 다시 만들면 임베딩에 교재 약 1시간, Wiki 약 5시간이 걸린다. `data/`는 인덱스를 다시 만들 때의 입력이다.

### 0.2 구조와 파일 형식 (`<kb>` = `textbooks` 또는 `wiki`)

| 파일 | 형식 |
|---|---|
| `data/sections_<kb>.jsonl` | **트리.** 한 줄이 한 섹션: `{doc_id, kb, domain(교재) / domains(Wiki), doc_title, seq, path, text}`. `seq`는 문서 안 순서, `path`는 루트부터의 제목 목록이다. 부모·자식 ID는 따로 없고 `path`의 접두어로 계층을 안다. |
| `index/<kb>/chunks.jsonl` | **트리의 잎(청크).** `{chunk_id, doc_id, sec, path, part, text}`. `chunk_id`는 `vectors.npy`의 행 번호다. 200자 미만 섹션은 다음 섹션에 합쳤고, `sec`는 합친 뒤의 섹션 번호다(KB 전체에서 0부터, `sections`의 `seq`와 다름). 같은 `sec`의 청크는 한 섹션을 1,200자 이하로 나눈 조각이고 `part` 순서다. |
| `index/<kb>/docs.jsonl` | `{doc_id, kb, doc_title, domain / domains}` |
| `index/<kb>/entities.json` | **엔티티 그래프.** `{"links": {엔티티 키: [chunk_id, ...]}, "surface": {키: 원래 표기}}`. 엔티티 → 청크 링크만 있고 엔티티끼리의 간선은 없다. 섹션 안의 이웃 청크는 `sec`로 찾는다. |
| `index/<kb>/vectors.npy` | float32 `[청크 수, 1024]`, L2 정규화. 입력은 `breadcrumb + 줄바꿈 + 본문`(breadcrumb = `문서 제목 > path...`), 모델 `solar-embedding-2-passage`. query는 `solar-embedding-2-query`로 임베딩한다. |
| `index/<kb>/bm25.npz`, `bm25_vocab.json` | scipy sparse 행렬 `[청크, 단어]`(BM25 가중치, k1 1.2, b 0.75, breadcrumb+본문). `bm25_vocab.json`은 `{단어: 열 번호}`. |
| `index/<kb>/build_meta.json` | 구축 설정, 입력 SHA-256, 청크 수, 완료 시각 |

엔티티 그래프는 LLM 없이 원본에 이미 표시된 구조로 만들었다(`build_aux.py` 첫 주석).
- OpenStax: `<span data-type="term">` 용어 → 그 책에서 처음 나오는 청크와 Key Terms 청크
- Wikipedia: 문서 제목 → 그 문서의 첫 청크
- **OpenStax가 아닌 교재 24개 문서(doc_id가 L·PS·B·PH·H로 시작)는 링크가 없다.**
- 키는 `build_aux.norm_terms`로 정규화했다(소문자, 불용어 제거, 간단한 복수형 제거).
- 규모: 교재 키 17,268개·링크 32,227개, Wiki 키 21,196개·링크 21,755개.

청크 수는 교재 76,504개(48개 문서), Wiki 514,594개(22,068개 문서)다. 트리 텍스트는 B1(`../mmlu_b1/`) 추출 텍스트와
문서별로 같다(`data/tree_report_<kb>.json`의 `text_equals_b1`).

### 0.3 불러오기

파일은 json, numpy, scipy로 바로 읽을 수 있다. 이 폴더의 코드로 읽으려면:

```python
from bookrag_retriever import TreeIndex
ix = TreeIndex("textbooks")   # index/textbooks/ (API 호출 없음)
# ix.chunks, ix.docs, ix.vectors (memory-map), ix.sec_chunks {sec: [chunk_id]},
# ix.links, ix.surface (엔티티 그래프), ix.bm25, ix.vocab
```

이때 필요한 코드는 이 폴더의 `bookrag_config.py`, `bookrag_retriever.py`, `build_aux.py`, `build_tree_index.py`와
`../mmlu_b1/config.py`, `../mmlu_b1/build_index.py`, `../llm.py`, `../retriever.py`다(numpy, scipy, pandas, openai).

### 0.4 참고: wiseji의 검색(v2)

wiseji가 이 구조를 검색에 쓴 방식(Formulator + dense/BM25 + 섹션 점수 + 엔티티 그래프 + skyline)은 3절에, dev 결과는
1절에 있다. `python run_retrieve.py --kbs textbooks wiki --split dev --output logs/<이름>.jsonl`로 실행하고(문항당 LLM 1회),
dev 500문항의 v2 검색 결과는 `logs/retr_bookrag_tw_v2_dev.jsonl`에 있다.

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

### 1.5 Diagnosis: evidence found vs evidence used (12/06, `logs/run_d1_dev.sh`, `logs/run_salv_noctx_dev.sh`)

D1 evidence rate (`../mmlu_rag2/evidence.py` unchanged; analysis only, the judge sees the gold answer;
share of questions with at least one passage labelled 2). B1 on the 170 was judged again in the same
session as a control. Unlabelled questions (label count ≠ passage count; the judge prompt shows five
slots) are left out: 5–9 of 170, 5–10 of 150.

| retrieval | passages / chars | 170 all-cut | on G-wrong | dev 150 |
|---|---|---:|---:|---:|
| B1-TW (control rerun / earlier) | 5 / ~2.5k | 30.6 / 30.6% | 25.8 / 27.0% | – / 46.7% |
| HyDE (`../mmlu_rag2`, two judgments) | 5 / ~2.5k | 45.0 / 37.6% | 43.2 / 33.7% | – |
| BookRAG-T v1 | 6 / 6.7k | 34.2% | 31.8% | 42.9% |
| BookRAG-TW v1 | 6 / 6.2k | 51.5% | 43.0% | 58.3% |
| BookRAG-TW v2 | 3 / 3.0k | 36.4% | 29.8% | 49.0% |

BookRAG-TW v1 has the highest rate measured so far, but with 2.5× the text of B1 / HyDE, so the
rates are not equal-budget comparisons.

Accuracy on the 170 by D1 label of the BookRAG passages (G = no retrieval, first run / rerun):

| run | decisive passage | n | BookRAG + G | G |
|---|---|---:|---:|---:|
| v1 TW | yes | 84 | 48.8% | 56.0 / 57.1% |
| v1 TW | no | 79 | 35.4% | 38.0 / 45.6% |
| v2 TW | yes | 60 | 61.7% | 58.3 / 66.7% |
| v2 TW | no | 105 | 40.0% | 43.8 / 45.7% |

Paired tests on these subsets (12/06, recomputed with the all-one vote of `../mmlu_rag2/analyze.py`;
"+a/−b" = BookRAG + G only / G only):

| run | decisive passage | vs G first | vs G rerun | G first vs rerun |
|---|---|---|---|---|
| v1 TW | yes | +8/−14, p=0.29 | +6/−13, p=0.17 | +4/−5, p=1.00 |
| v1 TW | no | +9/−11, p=0.82 | +5/−13, p=0.10 | +2/−8, p=0.11 |
| v2 TW | yes | +9/−7, p=0.80 | +4/−7, p=0.55 | +2/−7, p=0.18 |
| v2 TW | no | +12/−16, p=0.57 | +14/−20, p=0.39 | +4/−6, p=0.75 |

Same split on dev 150 (D1 labels of `logs/d1_bookrag_tw*_dev150.jsonl`): v1 decisive 84 q, 79.8% vs
G 79.8 / 83.3% (p=1.00 / 0.58); none 60 q, 61.7% vs 66.7 / 65.0%. v2 decisive 71 q, 78.9% vs 78.9 /
81.7%; none 74 q, 70.3% vs 68.9 / 68.9% (all p≥0.5).

Notes on the 170: the set is defined by G's own samples being all cut off, so it is not symmetric
between the runs. On it, BookRAG-TW + G has fewer all-cut questions (v1 decisive: 64 vs 84) and a
higher accuracy before salvage (v1 decisive 31.0% vs G 19.0%; v2 decisive 46.7% vs 21.7%). The salvage
rerun alone moves G by up to 7.6%p on these subsets.

Passages only in the reasoning calls, salvage without passages (same reasoning samples, calls unchanged):
v1 70.2% (= with passages in salvage, +6/−6), v2 71.8% (+1.0%p vs 70.8%, +13/−8, p=0.38). Against G:
v1 −4.4 / −5.8%p (p=0.010 / 0.001), v2 −2.8 / −4.2%p (p=0.11 / 0.015). Before salvage ("plain"):
v1 58.4%, v2 59.8% vs G 62.6% (on all 500: v1 +28/−49, p=0.022; v2 +32/−46, p=0.14).

Questions G got right in both runs but BookRAG-TW + G got wrong: v1 44, v2 42 (28 in both); 28–29 of
them had all three reasoning samples cut off in the BookRAG run. The reverse: v1 20, v2 18.
Inspected law / philosophy losses (15): mostly passages on the topic without the deciding fact
(e.g. general utilitarianism for a Ross question, Rawls for an Ashford question).

## 2. Judgment (tentative, not verified)

- (12/06, 1.5, revised the same day) Whether the loss comes from finding or from using the passages
  is not settled by these data. The first reading ("even with a decisive passage it is below G") does
  not hold up: v1 −7.2%p on 84 questions is not significant (p=0.17–0.29), v2 and dev 150 show no
  difference, the salvage rerun alone moves G by a similar amount, the 170 are selected on G's
  truncation, and D1 labels are lenient and unstable. What holds: BookRAG + G is below G on all 500
  (p=0.001–0.03), and for v1 already before salvage (p=0.022; v2 p=0.14). Taking the passages out of
  the salvage call did not change accuracy, which does not rule out a small effect. Changing how
  passages enter the reasoning calls and improving retrieval (e.g. entity links for the non-OpenStax
  textbooks) remain equally open candidates.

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
| `logs/run_d1_dev.sh`, `logs/run_salv_noctx_dev.sh` | D1 of BookRAG retrieval; salvage without passages |

Each run writes `*.meta.json` with the git commit and settings. Results: `results/*.csv`;
logs: `logs/*.jsonl`. Paired tests: `../mmlu_b1/compare.py` (none vote, with a gold file restricted
to dev questions) and the all-one vote of `../mmlu_rag2/analyze.py` for G.
