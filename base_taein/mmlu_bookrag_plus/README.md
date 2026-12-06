# MMLU-Pro BookRAG + RAG techniques (HyDE, CRAG, context compression)

MMLU-Pro only. BookRAG v2 retrieval (`../mmlu_bookrag/`, imported unchanged) combined with three
RAG techniques. Answers use G (`../mmlu_rag2/`: reasoning low, T=1.0, combined salvage) so each run
is compared with the matching run without retrieval.

- dev/test split `../mmlu_improved/splits/split.csv`. **Everything below is dev 500. Test has not been used.**
- Status (12/07): dev runs done (two rounds, 12/06). **No final system chosen.**
- Imported, not modified: `../mmlu_bookrag/bookrag_retriever.py` (v2, commit `05df805`),
  `../mmlu_rag2/run_gen.py`, `salvage.py`, `analyze.py`, `../mmlu_b1/` (embedding helper).

## 1. Techniques

| run | what is added to BookRAG v2 | LLM calls / question (max) |
|---|---|---|
| HyDE | the Formulator also writes a ~120-word hypothetical background passage in the same call; that passage is one more retrieval query (dense and BM25). It is never shown to the answer calls. Context as v2 (3 chunks / 3,000 chars). | Formulator 1 + reasoning 3 + salvage 1 = 5 |
| CRAG | retrieval evaluator (Yan et al. 2024, CRAG) on a wider list (6 chunks / 7,000 chars, same scores as HyDE): one call, no answer shown, labels each passage 2 decisive / 1 on topic / 0 irrelevant and copies the deciding sentences. Some label 2 → context = those sentences (knowledge strips; a passage whose copied sentences are not found verbatim is kept whole). None → no context (answered like G). No web search; the evaluator is the LLM, not a tuned model. | Formulator 1 + evaluator 1 + reasoning **2** + salvage 1 = 5 |
| Comp | extractive compression, no LLM: sentences of the same 6-chunk list scored by the best cosine with the question and the HyDE passage (solar-embedding-2), best first up to 1,500 chars, put back in passage order under each breadcrumb. | Formulator 1 + reasoning 3 + salvage 1 = 5 |

Variants (second round)
- CRAGk: CRAG with keyed evaluator output (`crag.py --keyed`, one entry per passage number; a missing
  entry counts as label 0). In the first CRAG run 68 of 500 evaluator outputs had a wrong label count and
  were treated as "no context". All 500 were judged again with the keyed format.
- Comp-noHyDE: Comp on BookRAG v2 retrieval without HyDE (`retrieve_plus.py --plans-from` the v1
  Formulator plans, as v2 did; the 3-chunk context equals the v2 log on 3 checked questions);
  sentences scored by the question only.
- Comp800: Comp with a budget of 800 chars.

Why these: the 12/06 diagnosis in `../mmlu_bookrag/README.md` 1.5 found that BookRAG passages often
contain the deciding fact but lower accuracy, mostly through on-topic passages without it. CRAG and
compression remove such text before the answer calls; HyDE gave the highest evidence rate among
single-query retrievals in attempt 2.

CRAG has only 2 reasoning samples (call limit), so it is compared with 2-sample runs: G2 (first 2
samples of the no-retrieval G log + a new combined salvage on those 2) and HyDE-G2 (same from the
HyDE run). Questions where CRAG gives no context reuse the first 2 G samples (the system would send
the same B0 messages), so CRAG and G2 differ only on the questions that got context.

## 2. Settings

- All calls `solar-mini4-260922`, `max_tokens` ≤ 4096. Formulator and evaluator: reasoning none, T=0,
  JSON output (max_tokens 768 / 1,500). Answer calls: B1 prompt format (`SYSTEM_B1`, `Context: [1] ...`),
  reasoning low, T=1.0; combined salvage: reasoning none, T=1.0 (as in `../mmlu_rag2`).
- Vote: finished samples + the combined salvage answer counted once ("all-one"); tie → first answer.
- Retrieval: textbooks + Wikipedia BookRAG indexes (`../mmlu_bookrag/index/`).

## 3. Results (dev 500)

`python compare_runs.py ...` (last commands of `logs/run_plus_dev.sh`, `logs/run_plus2_dev.sh`).
Errors 0 in every step (retrieval, evaluator, reasoning, salvage). Calls include the Formulator / evaluator.

| run | acc | truncated samples | q all cut | calls mean / max | business | history | law | philosophy | psychology |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| G, no retrieval (`../mmlu_rag2`) | 74.6 | 693/1500 | 170 | 3.59 / 4 | 89.1 | 69.8 | 63.4 | 72.3 | 78.2 |
| BookRAG v2 + G (`../mmlu_bookrag`) | 70.8 | 709/1500 | 179 | 4.58 / 5 | 88.1 | 61.5 | 61.4 | 63.4 | 79.2 |
| HyDE + G | 70.0 | 738/1500 | 188 | 4.60 / 5 | 83.2 | 67.7 | 58.4 | 64.4 | 76.2 |
| Comp + G | 72.6 | 747/1500 | 195 | 4.60 / 5 | 89.1 | 65.6 | 65.3 | 68.3 | 74.3 |
| Comp-noHyDE + G | 73.2 | 737/1500 | 189 | 4.60 / 5 | 91.1 | 65.6 | 61.4 | 69.3 | 78.2 |
| Comp800 + G | 71.2 | 725/1500 | 189 | 4.58 / 5 | 86.1 | 60.4 | 60.4 | 70.3 | 78.2 |
| G2, no retrieval (2 samples) | 73.8 | 461/1000 | 188 | 2.55 / 3 | 87.1 | 62.5 | 67.3 | 73.3 | 78.2 |
| HyDE-G2 (2 samples) | 69.8 | 502/1000 | 213 | 3.58 / 4 | 84.2 | 64.6 | 58.4 | 62.4 | 79.2 |
| CRAG (2 samples, 68 unparsed) | 70.6 | 461/1000 | 197 | 4.53 / 5 | 88.1 | 64.6 | 60.4 | 65.3 | 74.3 |
| CRAGk (2 samples) | 71.6 | 460/1000 | 190 | 4.54 / 5 | 89.1 | 62.5 | 62.4 | 66.3 | 77.2 |

Paired comparisons (exact McNemar; "+a/−b" = questions only the first / only the second gets right):

| comparison | diff | +/− | p |
|---|---:|---|---:|
| G vs HyDE | +4.6 | +48/−25 | 0.010 |
| G vs Comp | +2.0 | +37/−27 | 0.26 |
| G vs Comp-noHyDE | +1.4 | +39/−32 | 0.48 |
| G vs Comp800 | +3.4 | +45/−28 | 0.060 |
| v2 vs HyDE | +0.8 | +25/−21 | 0.66 |
| v2 vs Comp | −1.8 | +21/−30 | 0.26 |
| v2 vs Comp-noHyDE | −2.4 | +24/−36 | 0.16 |
| HyDE vs Comp | −2.6 | +17/−30 | 0.079 |
| Comp vs Comp-noHyDE | −0.6 | +25/−28 | 0.78 |
| Comp vs Comp800 | +1.4 | +25/−18 | 0.36 |
| G2 vs HyDE-G2 | +4.0 | +50/−30 | 0.033 |
| G2 vs CRAG | +3.2 | +41/−25 | 0.064 |
| G2 vs CRAGk | +2.2 | +40/−29 | 0.23 |
| HyDE-G2 vs CRAGk | −1.8 | +24/−33 | 0.29 |
| CRAG vs CRAGk | −1.0 | +20/−25 | 0.55 |
| G vs G2 | +0.8 | +19/−15 | 0.61 |

Retrieval and filter statistics
- HyDE retrieval: Formulator unparsed 1 (that question had no HyDE passage); context 3.00 chunks,
  2,997 chars; textbooks 57% / wiki 43% of context chunks.
- CRAG evaluator: list format 68/500 unparsed, context on 398 questions; keyed format (CRAGk) 0 unparsed,
  context on 391 questions, 1.99 label-2 passages per such question, copied sentences not found verbatim
  21 of 778 (kept whole), context 1,075 chars (strips) vs 2,151 (whole label-2 passages).
- Compression, context chars / kept sentences per question (candidates ≈ 53): Comp 2,048 / 12.0,
  Comp-noHyDE 2,055 / 12.5, Comp800 1,209 / 6.5 (chars include breadcrumb lines).

## 4. Judgment (tentative, not verified)

- No technique gave BookRAG a gain over the matching run without retrieval. Closest: Comp-noHyDE
  (−1.4%p vs G, p=0.48); CRAGk −2.2%p vs G2 (p=0.23).
- HyDE does not help: v2 vs HyDE p=0.66, Comp vs Comp-noHyDE p=0.78.
- Removing text before the answer calls (compression, CRAG strips) reduced the loss compared with passing
  whole passages, but the differences are not significant (HyDE vs Comp p=0.079, HyDE-G2 vs CRAGk p=0.29).
  A smaller budget (800) is not better than 1,500 (p=0.36).
- Truncation does not fall with shorter context (G 693; Comp 747, Comp800 725), so the remaining loss is
  not explained by context length.
- Differences among the compression / CRAG variants are within run-to-run variation.
- Dev configurations compared in this folder: 8 (HyDE, Comp, CRAG, G2, HyDE-G2, CRAGk, Comp-noHyDE, Comp800).

## 5. Files

| file | role |
|---|---|
| `retrieve_plus.py` | Formulator + HyDE, BookRAG v2 retrieval; writes `retrieved` (3 / 3,000) and `pool` (6 / 7,000); `--plans-from` reuses earlier plans (no HyDE) |
| `crag.py` | CRAG evaluator on `pool` (`--keyed` for CRAGk) → strips / whole-passage hits files and the ids with context |
| `compress.py` | sentence-level compression of `pool` (`--budget`) |
| `make_log.py` | first n samples of a log, optionally merged with another log (CRAG + G2) |
| `compare_runs.py` | all-one accuracy per run, field accuracy, paired McNemar for every pair |
| `logs/run_retr_hyde_dev.sh`, `logs/run_plus_dev.sh`, `logs/run_plus2_dev.sh` | exact commands of the dev runs |
| `results/*.csv` | `question_id,responses` of the reasoning step (before salvage) |
