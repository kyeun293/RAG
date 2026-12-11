# MMLU-Pro BookRAG: fixed front call + 4 agent calls

MMLU-Pro only. Each question gets at most 5 LLM calls (retrieval and embedding not counted):

- **1 fixed front call**: domain classification + query rewriting (`front.py`). It is a temporary
  stand-in, to be replaced by a teammate's version in the final system, and is kept fixed while the
  agent calls are designed.
- **4 agent calls**: the part being designed here.

- dev/test split `../mmlu_improved/splits/split.csv`. Test is not used until the final report.
- Status (12/10): front call fixed (v5, section 1.4). Agent candidates A1–A4 run on dev (section 2).
  No final agent chosen.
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

## 2. Agent candidates (dev 500)

Each candidate = front v5 (1 call) + an existing BookRAG technique + G as the 4 agent calls. Only the
plans change: front v5 run 1 (`logs/front_v5_run1_dev.jsonl`) instead of the old Formulator.
Retrieval, compression and answering code are imported unchanged.

G = 3 reasoning samples (solar-mini4, reasoning low, T=1.0, max_tokens 4096,
`../mmlu_rag2/run_gen.py --hits-from`) + 1 combined salvage call for the truncated samples
(`../mmlu_rag2/salvage.py --combined`, reasoning none), vote "all-one" (salvage answer counted once).
Calls per question: front 1 + reasoning 3 + salvage ≤ 1 = max 5.

| run | retrieval / context | script |
|---|---|---|
| A1 | BookRAG-TW v2, 3 chunks / ≤ 3,000 chars (`logs/retr_front_v5_tw_dev.jsonl`, the C3b retrieval of section 1.4) | `logs/run_g_front_v5_tw_dev.sh` |
| A2 | Comp-noHyDE: 6-chunk pool from the same scores (`../mmlu_bookrag_plus/retrieve_plus.py --plans-from`), sentences ranked by embedding similarity to the question only, 1,500 chars (`../mmlu_bookrag_plus/compress.py`, no LLM call) | `logs/run_compnohyde_front_v5_tw_dev.sh` |

Run 12/10, at commit `24f379d1` (code unchanged since). The two runs overlapped in time; 0 API errors.

### 2.1 Results (objective)

Comparison: `../mmlu_bookrag_plus/compare_runs.py` (all-one vote, exact McNemar on the same 500
questions). G and G rerun = G without retrieval (`../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl`,
salvage `.salvage_all.jsonl` / `.salvage_all_rerun.jsonl`); v2 and Comp-noHyDE = the same techniques
with the old Formulator plans (`../mmlu_bookrag/`, `../mmlu_bookrag_plus/`).

| run | plans | acc | truncated / 1,500 | all 3 cut | salvage | calls mean / max | busi | hist | law | phil | psyc |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| G | – | 74.6% | 693 | 170 | 296/296 | 3.59 / 4 | 89.1 | 69.8 | 63.4 | 72.3 | 78.2 |
| G rerun | – | 76.0% | 693 | 170 | 296/296 | 3.59 / 4 | 88.1 | 68.8 | 69.3 | 73.3 | 80.2 |
| v2 | old Formulator | 70.8% | 709 | 179 | 289/289 | 4.58 / 5 | 88.1 | 61.5 | 61.4 | 63.4 | 79.2 |
| Comp-noHyDE | old Formulator | 73.2% | 737 | 189 | 301/301 | 4.60 / 5 | 91.1 | 65.6 | 61.4 | 69.3 | 78.2 |
| **A1** | front v5 | 71.4% | 738 | 191 | 302/302 | 4.60 / 5 | 86.1 | 62.5 | 64.4 | 66.3 | 77.2 |
| **A2** | front v5 | 73.0% | 732 | 185 | 298/298 | 4.60 / 5 | 87.1 | 67.7 | 66.3 | 65.3 | 78.2 |

Paired (first − second, +first only / −second only):

| pair | diff | wins / losses | p |
|---|---:|---:|---:|
| A1 vs G | −3.2%p | +26 / −42 | 0.068 |
| A1 vs G rerun | −4.6%p | +19 / −42 | 0.004 |
| A2 vs G | −1.6%p | +29 / −37 | 0.389 |
| A2 vs G rerun | −3.0%p | +23 / −38 | 0.072 |
| A1 vs v2 | +0.6%p | +22 / −19 | 0.755 |
| A2 vs Comp-noHyDE | −0.2%p | +27 / −28 | 1.000 |
| A2 vs A1 | +1.6%p | +29 / −21 | 0.322 |

Field numbers are about 100 questions each and were not tested.

Run details:
- Before salvage (3 reasoning samples only): A1 60.0%, A2 61.4%. Completion tokens median 3,809 (A1) /
  3,615 (A2), p95 4,096.
- A2 retrieval: 500 questions, 0 errors, 1 front plan unparsed (used without a domain), pool 6 chunks
  per question, context (v2 list) textbooks 60% / wiki 40%. Compression: 0 empty, 5.08 passages and
  12.6 of 53.8 sentences per question, 2,057 context chars per question (with breadcrumb lines).
- A2 ran the retrieval again (`logs/retr_front_v5_plus_tw_dev.jsonl`). Its 3-chunk list differs from
  `logs/retr_front_v5_tw_dev.jsonl` in 3 of 500 questions: query embeddings differ slightly between
  calls (scores move by ~0.0005), which swaps near-tied chunks.

### 2.2 Reading (judgement, not a decision)

- Neither candidate was higher than G without retrieval; A1 is significantly lower than the G rerun
  and A2 is not significantly different from either G run (dev CI half-width ±3–4%p).
- Swapping the old Formulator for front v5 did not change accuracy for either technique (p = 0.76,
  1.00), consistent with the C3b result (D1 not lower).
- The number of truncated samples is higher with context (732–738 vs 693), as in the earlier BookRAG runs.

### 2.3 CRAG candidates A3, A4 (2 reasoning samples)

Same as CRAG / CRAGk of `../mmlu_bookrag_plus/` (README there), with front v5 plans. The evaluator call
(`../mmlu_bookrag_plus/crag.py`, reasoning none, T=0, JSON, does not see the answer) labels the 6-chunk
pool 2 / 1 / 0; the copied deciding sentences of label-2 chunks are the context. Questions with no
label-2 chunk (or an unparsed evaluator output) get no context and reuse the first 2 samples of the
no-retrieval G log (same B0 messages, `../mmlu_bookrag_plus/make_log.py`). Then 1 combined salvage call.
Calls per question: front 1 + evaluator 1 + reasoning 2 + salvage ≤ 1 = max 5.

| run | evaluator output format | pool | script |
|---|---|---|---|
| A3 | list (`crag.py`, as CRAG) | `logs/retr_front_v5_plus_tw_dev.jsonl` (front v5 plans, no HyDE passage; same pool as A2) | `logs/run_crag_front_v5_tw_dev.sh` |
| A4 | keyed per passage (`crag.py --keyed`, as CRAGk) | same | same |

Difference from the earlier CRAG / CRAGk: those pools came from the old Formulator plans **plus the HyDE
passage** as an extra query; here there is no HyDE passage. So A3 vs CRAG and A4 vs CRAGk change two
things (plans, HyDE).

Run 12/10 at commit `ac0169b3` (code unchanged), A3 and A4 at the same time.
Rerun of 1 question: in A4 the evaluator call for `mmlupro-1796` failed with 429 after all retries
(the two evaluators ran at the same time) and the question was first treated as "no context". The
evaluator was called again for that question only (labels `[0,0,0,0,2,0]`), then its 2 reasoning
samples (`run_gen.py --resume`, the other 394 skipped) and its salvage call. Its result did not change
(correct before and after: both times 2 truncated samples, salvage E = gold). Files before the fix:
`*.before_fix1796`; rerun outputs: `logs/fix1796_*`, `logs/fix1796.out`. The evaluator record carries a
`rerun` field. `logs/cragk_front_v5_strips_re-low_n2_dev.meta.json` was rewritten by the resume run
(original in `.before_fix1796`).

#### Results (objective)

Evaluator (500 questions; A4 after the fix):

| run | with context (label 2) | no context | unparsed | API errors | label-2 chunks / q | quotes not found (chunk kept whole) | context chars / q |
|---|---:|---:|---:|---:|---:|---:|---:|
| A3 | 398 | 102 | 57 | 0 | 2.44 | 21 / 972 | 1,218 |
| A4 | 395 | 105 | 0 | 0 | 1.95 | 28 / 772 | 1,082 |
| CRAG (old plans + HyDE) | 398 | 102 | 68 | 0 | 2.47 | 26 / 982 | 1,213 |
| CRAGk (old plans + HyDE) | 391 | 109 | 0 | 0 | 1.99 | 21 / 778 | 1,075 |

A4 numbers before the fix: 394 with context, 1 API error. "Chars" counts questions with context only.

Accuracy (`../mmlu_bookrag_plus/compare_runs.py`, all-one; G2 = first 2 samples of the no-retrieval G
+ combined salvage, `../mmlu_bookrag_plus/logs/g2_dev.jsonl`). Output: `logs/compare_crag_front_v5.out`.

| run | acc | truncated / 1,000 | both cut | salvage | calls mean / max | busi | hist | law | phil | psyc |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| G2 | 73.8% | 461 | 188 | 273/273 | 2.55 / 3 | 87.1 | 62.5 | 67.3 | 73.3 | 78.2 |
| CRAG | 70.6% | 461 | 197 | 264/264 | 4.53 / 5 | 88.1 | 64.6 | 60.4 | 65.3 | 74.3 |
| CRAGk | 71.6% | 460 | 190 | 270/270 | 4.54 / 5 | 89.1 | 62.5 | 62.4 | 66.3 | 77.2 |
| **A3** | 68.8% | 473 | 195 | 278/278 | 4.56 / 5 | 84.2 | 62.5 | 61.4 | 62.4 | 73.3 |
| **A4** | 71.2% | 452 | 191 | 261/261 | 4.52 / 5 | 84.2 | 67.7 | 58.4 | 67.3 | 78.2 |

| pair | diff | wins / losses | p |
|---|---:|---:|---:|
| A3 vs G2 | −5.0%p | +18 / −43 | 0.002 |
| A4 vs G2 | −2.6%p | +29 / −42 | 0.154 |
| A3 vs CRAG | −1.8%p | +18 / −27 | 0.233 |
| A4 vs CRAGk | −0.4%p | +24 / −26 | 0.888 |
| A4 vs A3 | +2.4%p | +34 / −22 | 0.141 |

Field numbers are about 100 questions each and were not tested.

#### Reading (judgement, not a decision)

- Neither CRAG candidate was higher than G2; A3 is significantly lower and A4 is not significantly
  different.
- The list output format again failed to parse for about 11% of questions (57 vs 68 earlier); the keyed
  format had no parse failure. A3 vs A4 is not significant.
- Running two evaluators at the same time hit the rate limit once; later parallel evaluator runs
  should use fewer workers.

## 3. Per-option BookRAG evidence and a verifier call (12/10–11, criteria set before implementation)

Both reuse the 3 reasoning samples of the no-retrieval G log (`../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl`,
reasoning low, T=1.0, no context in the reasoning calls), so every run here differs from G only in the 4th
agent call. Calls per question: front 1 + reasoning 3 + 4th call ≤ 1 = max 5. Comparison runs with the same
reasoning samples: G (combined salvage) 74.6%, G salvage rerun 76.0%, salvage minimal 76.2%, B1 per-option
passages in the salvage call 76.6% (`../mmlu_rag2/README.md`).

### 3.1 Experiment E: per-option BookRAG passages in the salvage call

Same as the B1 per-option salvage run (`../mmlu_rag2/salvage.py --combined --option-evidence`, unchanged),
but the passages come from BookRAG-TW v2 retrieval (`../mmlu_bookrag/bookrag_retriever.py`, unchanged), run
once per option: prompt = stem + that one option, plan = front v5 run 1 plan with `queries` emptied (the
prompt itself is the option query); top-2 chunks of the output per option.

Variant choice, rule fixed before the run:
- (a) keep the front concepts (dense query, BM25 words, entity match); (c) drop them (domain only).
- Overlap measured on the 296 questions with a combined salvage call (the only questions where the passages
  are used), against the B1 per-option passages of the same questions: unique-chunk ratio = distinct chunks /
  (2 × number of options), mean over questions; also share of questions where every option has the same
  top-1 chunk, and share of chunks already in the A1 question-level context.
- (a) is used if its unique-chunk ratio is not lower than B1's by 10%p or more (10%p is an arbitrary
  threshold). Otherwise (c) is retrieved on the same questions and used only if its ratio is higher than
  (a)'s by 10%p or more.
- No tuning: one run. Validity: max 5 calls, 0 API errors after resume, salvage parse failures ≤ 1%.

### 3.2 Experiment V: 3-sample vote + 1 verifier / re-answer call

The 4th call sees the question, per-option passages and the 3 earlier attempts (final answer text of
finished samples, reasoning of cut-off samples), checks for each option whether the passages agree with
the answer, and gives the final answer (re-answers when they do not agree). Unparsed or cut-off verifier
output → vote of the finished samples (as G).

Validity (a run failing one is fixed and rerun, not counted as a result): V1 ≤ 5 calls per question;
V2 0 API errors after resume; V3 verifier parse failures ≤ 1% of its calls; V4 every final response has
exactly one `[ANSWER]: (X)`.

Combination rules (fixed now, computed offline from one run where the verifier is called on all 500):
R1 the verifier answer is final; R2 the verifier answer is one vote with the finished samples (all-one);
R3 the verifier answer is final only when the finished samples are not 3/3 unanimous (otherwise the call is
not made and the vote stands).

Success (stop tuning): the best rule of a run is higher than both G (74.6%) and the G salvage rerun (76.0%)
with paired exact McNemar p < 0.05. A success must then be compared with the same verifier without
passages (needed to attribute any gain to retrieval rather than to the extra check).

Stop without success: 8 verifier runs in total, or 3 runs in a row that do not raise the best accuracy so
far by ≥ 1.0%p, or 12/11 09:00 KST.

What may change between runs: prompt wording (short and exact), attempt content, passages (none, per-option
k, re-retrieval for the voted option), reasoning effort of the verifier (none / low). All choices are made
on dev 500; every run counts toward the number of dev comparisons.

### 3.3 Results (dev 500, 12/10, objective)

Runs: `logs/run_opt_verify_dev.sh` (retrieval, E, V1, V0; report in `logs/report_v1.out`) and
`logs/run_verify_v2v3_dev.sh` (V2, V3; `logs/report_v3.out`). Code at commit `db1f4db6`; `verify.py` prompt p2
and the report's `changed` count fix were added after that commit (committed with this section). Verifier:
solar-mini4, T=0, max_tokens 4096. All runs: 0 API errors, 0 cut-off or unparsed verifier outputs, max 5 calls.

Overlap (296 salvage questions, top-2 per option; `logs/overlap_a.out`, `logs/overlap_ac.out`):

| passages | unique chunks | same top-1 for all options | in A1 context |
|---|---:|---:|---:|
| B1 per-option | 33.5% | 23.3% | – |
| BookRAG (a) concepts kept | 23.0% | 46.6% | 63.1% |
| BookRAG (c) domain only | 32.2% | 31.1% | 39.8% |

(a) was 10.5%p below B1, so (c) was retrieved; (c) was 9.2%p above (a), short of the 10%p rule, so (a) was used.
Per-option retrieval took about 2 s per question (500 questions, 4 threads), 0 errors.

Experiment E (BookRAG per-option passages in the combined salvage call, 296 calls): **75.6%**, calls 3.59 / 4
agent (+1 front). vs G 74.6% +10/−5 p=0.30; vs G rerun 76.0% +9/−11 p=0.82; vs G minimal 76.2% +7/−10 p=0.63;
vs B1 per-option 76.6% +7/−12 p=0.36.

Experiment V (verifier on all 500; R1–R3 from README 3.2; agent calls R1/R2 4.00, R3 3.60):

| run | prompt | passages | effort | changed majority | R1 | R2 | R3 |
|---|---|---|---|---:|---:|---:|---:|
| V1 | p1 (keep unless contradicted) | BookRAG (a), k=2, deduplicated | none | 7 | 74.8% | 75.0% | 74.8% |
| V0 | p1 | none | none | 3 | 75.2% | 75.2% | 75.2% |
| V2 | p1 | BookRAG (a) | minimal | 6 | 74.4% | 74.4% | 74.4% |
| V3 | p2 (neutral re-answer) | BookRAG (a) | none | 12 | 73.8% | 74.2% | 74.0% |

Paired (exact McNemar), best rule of each run: V1 R2 vs G +10/−8 p=0.82, vs G rerun +7/−12 p=0.36;
V0 vs G +12/−9 p=0.66, vs G rerun +6/−10 p=0.45; V1 R2 vs V0 (with vs without passages) not tested;
V2 R2 vs G rerun +6/−14 p=0.12; V3 R2 vs G rerun +5/−14 p=0.064, vs G minimal +4/−14 p=0.031,
vs B1 per-option +6/−18 p=0.023. All pairs: `logs/report_v3.out`.

By vote pattern of the 3 samples (4th-call answer alone correct / n): 0 cut 193 (V1) of 204; 1 cut 54–55 of 69
for all runs; 2 cut V1 42, V0 44, salvage runs 33–38 of 57; 3 cut (no finished sample) V1 84, V0 85, salvage
runs 81–91 of 170.

Stopping: none reached the success rule (p < 0.05 above both G and G rerun). V0, V2, V3 were 3 runs in a row
that did not raise the best so far (V1 75.0%) by ≥ 1.0%p, so tuning stopped after 4 verifier runs (12/10 23:07).
`research.py` (re-retrieval for the candidate letters) was written but not run: offline, its candidates
contained the gold letter in 51 of the 170 all-cut questions (gold used for this check only).

Dev comparisons added: E, V0–V3 (5 runs; R1–R3 are offline rules of each run).

### 3.4 Mixed reasoning effort for the 3 samples (12/11, criteria set before the runs)

The 3 reasoning calls take samples from two existing dev logs of the same B0 prompt and T=1.0:
low = `../mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl` (the G samples), minimal =
`../mmlu_rag2/logs/g_re-minimal_vote_t10_dev.jsonl`. Every call is independent, so taking sample i of one log
equals making that call; the sequential rules (S) are exact for the same reason (a later call's setting
depends only on earlier outputs). Samples are used in log order (low 1, 2, 3; minimal 1, 2, 3). Then one
combined salvage call for the cut-off samples (`../mmlu_rag2/salvage.py --combined`, unchanged, none, T=1.0)
is made again for each mix, because the existing G salvage saw all 3 low samples. Vote all-one.
Agent calls ≤ 4 (+ front 1).

| mix | samples |
|---|---|
| M1 | low 1, low 2, minimal 1 |
| M2 | low 1, minimal 1, minimal 2 |
| S1 | low 1; if it was cut off: minimal 1, minimal 2; else low 2, low 3 |
| S2 | low 1, low 2; if both were cut off: minimal 1; else low 3 |
| D1 | front v5 domain law: M1; other domains (and no domain): low 1–3 |
| D2 | front v5 domain law, history or philosophy: M1; others: low 1–3 |

Validity: 0 API errors after resume, salvage parse failures ≤ 1%. Success: higher than both G (74.6%) and the
G salvage rerun (76.0%) with paired exact McNemar p < 0.05. No tuning beyond these six; all six count as dev
comparisons. A mix that equals G on a question (D1, D2, S1, S2 when low samples are kept) still gets a new
salvage call there, so its difference from G includes salvage run-to-run noise (G vs rerun: +13/−6).

#### Results (dev 500, 12/11, objective)

`logs/run_mix_dev.sh`, `make_mix.py`; comparison `logs/compare_mix.out` (`../mmlu_bookrag_plus/compare_runs.py`,
all-one). 0 API errors, all salvage calls parsed. Agent calls max 4 (+ front 1).

| run | acc | truncated / 1,500 | all 3 cut | salvage calls | busi | hist | law | phil | psyc | vs G | vs G rerun |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| G | 74.6% | 693 | 170 | 296 | 89.1 | 69.8 | 63.4 | 72.3 | 78.2 | – | −1.4%p, p=0.17 |
| G rerun | 76.0% | 693 | 170 | 296 | 88.1 | 68.8 | 69.3 | 73.3 | 80.2 | | – |
| M1 | 68.4% | 465 | 4 | 273 | 85.1 | 62.5 | 54.5 | 65.3 | 74.3 | −6.2%p, +10/−41, p<0.001 | −7.6%p, p<0.001 |
| M2 | 68.2% | 245 | 0 | 239 | 83.2 | 62.5 | 56.4 | 65.3 | 73.3 | −6.4%p, +14/−46, p<0.001 | −7.8%p, p<0.001 |
| S1 | 70.2% | 321 | 0 | 296 | 87.1 | 63.5 | 58.4 | 67.3 | 74.3 | −4.4%p, +12/−34, p=0.002 | −5.8%p, p<0.001 |
| S2 | 69.4% | 527 | 4 | 296 | 87.1 | 63.5 | 54.5 | 66.3 | 75.2 | −5.2%p, +10/−36, p<0.001 | −6.6%p, p<0.001 |
| D1 | 72.8% | 610 | 98 | 289 | 88.1 | 68.8 | 55.4 | 71.3 | 80.2 | −1.8%p, +11/−20, p=0.15 | −3.2%p, p=0.009 |
| D2 | 70.0% | 520 | 37 | 278 | 87.1 | 63.5 | 55.4 | 65.3 | 78.2 | −4.6%p, +8/−31, p<0.001 | −6.0%p, p<0.001 |

No mix met the success rule; every mix was lower than G, significantly except D1 vs G (D1 vs G rerun p=0.009).
Between mixes: D1 > D2 +2.8%p (p=0.001); M1 vs M2 p=1.00; S1 vs S2 p=0.57. Field numbers (about 100
questions each) were not tested.

### 3.5 New reasoning samples: temperature, option shuffling, answer-budget sentence (12/11, criteria set before the runs)

Each variant makes 3 new reasoning calls per question (solar-mini4, reasoning low, max_tokens 4096, B0 prompt
unless stated) and one combined salvage call for the cut-off samples (reasoning none, T=1.0, the prompt text of
`../mmlu_rag2/salvage.py --combined`), vote all-one. Script `gen3.py`. Agent calls ≤ 4 (+ front 1).

| variant | change from G |
|---|---|
| T07 | reasoning calls at T=0.7 (G: 1.0) |
| SHUF | sample 1 sees the options in the original order, samples 2 and 3 in a random order (seeded by question id and sample); letters are mapped back before voting. The salvage call sees the original question and, for each attempt, its letter mapping |
| BUDGET | the system prompt adds "Your reasoning has a hard length limit. Check each option at most once; if you are still unsure, choose the most likely option instead of re-checking." (the salvage call uses the same system prompt) |

One run each, no tuning. Validity: 0 API errors after resume, salvage parse failures ≤ 1%. Success: higher than
both G (74.6%) and the G salvage rerun (76.0%) with paired exact McNemar p < 0.05. The reasoning samples are new,
so each difference includes sampling noise of the 3 reasoning calls (not only the salvage noise of G vs G rerun).
The three runs are made at the same time with 6 workers each (rate limit 100 RPM; 429 is retried, `--resume`
repeats only failed questions).

SHUF2 (added after the SHUF result, 12/11): the SHUF salvage call was found to answer far worse than G's (35% vs
58% correct on the salvaged questions; 31% where a shuffled attempt was included, 75% on the 28 questions with
only the original-order attempt cut), while the finished SHUF samples were as accurate as G's (88–91%). SHUF2
reuses the SHUF reasoning samples and repeats only the salvage call, showing each shuffled attempt's option list
as it saw it instead of a letter table, and adding "Give X as the letter of the question above." (`gen3.py
--salvage-style list --tag _list`). One run; counts as one more dev comparison.

#### Results (dev 500, 12/11, objective)

`logs/run_r3_dev.sh` (12:13–13:38, the three variants at the same time), SHUF2 salvage `logs/r3_SHUF_dev.salv_list.out`;
comparison `logs/compare_r3.out`. 0 API errors, 0 retries of whole runs; salvage parse failures: SHUF 1, others 0.

| run | acc | truncated / 1,500 | all 3 cut | salvage calls | salvage correct | busi | hist | law | phil | psyc | vs G | vs G rerun |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| G | 74.6% | 693 | 170 | 296 | 58.4% | 89.1 | 69.8 | 63.4 | 72.3 | 78.2 | – | p=0.17 |
| G rerun | 76.0% | 693 | 170 | 296 | 59.8% | 88.1 | 68.8 | 69.3 | 73.3 | 80.2 | | – |
| T07 | 74.2% | 598 | 131 | 264 | 57.2% | 89.1 | 67.7 | 66.3 | 68.3 | 79.2 | −0.4%p, +17/−19, p=0.87 | −1.8%p, p=0.21 |
| SHUF | 67.8% | 719 | 168 | 308 | 35.1% | 81.2 | 69.8 | 47.5 | 62.4 | 78.2 | −6.8%p, +17/−51, p<0.001 | −8.2%p, p<0.001 |
| SHUF2 | 66.2% | 719 | 168 | 308 | 28.2% | 81.2 | 63.5 | 42.6 | 64.4 | 79.2 | −8.4%p, +17/−59, p<0.001 | −9.8%p, p<0.001 |
| BUDGET | 74.0% | 687 | 167 | 290 | 58.3% | 90.1 | 66.7 | 65.3 | 68.3 | 79.2 | −0.6%p, +16/−19, p=0.74 | −2.0%p, p=0.15 |

- No variant met the success rule. T07 and BUDGET: no significant difference from G or G rerun. SHUF and SHUF2:
  significantly lower; SHUF vs SHUF2 p=0.28.
- SHUF finished samples were as accurate as G's (sample 1 / 2 / 3: 90.0 / 90.9 / 87.9% vs G 89.4 / 90.9 / 90.7%),
  so the letters were mapped back correctly; the loss is in the salvage call. In SHUF2, 119 of the 221 wrong
  salvage answers were the gold option's letter in a shuffled attempt's lettering.
- SHUF3 (`gen3.py --salvage-style per`: the call names the option each cut attempt supports in that attempt's
  letters, the code maps and votes) was tried on the first 40 dev questions only (27 salvage calls, outputs in a
  scratch directory, not in logs/): 25.9% correct, 5 unparsed. Not run on dev 500; SHUF stopped here.
- Field numbers (about 100 questions each) were not tested.

Dev comparisons added: T07, SHUF, SHUF2, BUDGET (4); SHUF3 partial (40 questions) not counted as a result.

### 3.6 G with the front output in the agent calls: FG, FGOE (12/11)

Up to 3.5 the no-retrieval G runs did not read the front output (the front call only counted toward the 5 calls).
Here every agent call uses the front v5 run 1 plan (`logs/front_v5_run1_dev.jsonl`, the call is not repeated).
Script `front_g.py`, run `logs/run_fg_dev.sh`. Agent = 3 new reasoning calls (low, T=1.0) + 1 combined salvage
call (none, T=1.0, `../mmlu_rag2/salvage.py --combined` prompt text), vote all-one. Calls: front 1 + agent ≤ 4.

| run | use of the plan |
|---|---|
| FG | system prompt "You are an expert **in {domain}** answering ..."; user message starts with "Key concepts (from a preprocessing step; they may be incomplete or off-target): c1; c2; ...". Same in the reasoning and salvage calls |
| FGOE | FG + per-option passages in the salvage call as Goe (`../mmlu_rag2/salvage.py --option-evidence`: B1 index, query = stem + one option, top 2 per option, textbooks + wiki, EVIDENCE_SENTENCE), but only chunks of documents of the front domain (textbook `domain`, wiki `domains` contains it) |

- The plan `queries` are not used. A plan without a domain (4 of 500) gets the plain B0 system prompt and unfiltered
  retrieval; empty concepts (1) → no concept line.
- Goe = G reasoning samples + per-option passages in the salvage call, no domain filter (`../mmlu_rag2/README.md`, 76.6%).
- FG and FGOE make their own reasoning samples, so FG vs FGOE also includes reasoning sampling noise.
- No success rule was set before the runs; one run each, no tuning.
- An earlier start of the same two runs without the front output (12/11 17:06, G and Goe with new reasoning samples)
  was stopped after 151 / 143 questions; logs kept as `logs/*.stopped1`, not counted as results.

#### Results (dev 500, 12/11, objective)

17:31–18:54, both runs at the same time (6 workers each); comparison `logs/compare_fg.out`
(`../mmlu_bookrag_plus/compare_runs.py`). 0 API errors, 0 retries of whole runs; salvage parse failures FG 0, FGOE 1.
Agent calls mean 3.61 (FG) / 3.60 (FGOE), max 4; with the front call max 5.

| run | acc | truncated / 1,500 | all 3 cut | salvage calls | salvage correct | finished samples correct (1 / 2 / 3) | busi | hist | law | phil | psyc |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| G | 74.6% | 693 | 170 | 296 | 58.4% | 89.4 / 90.9 / 90.7 | 89.1 | 69.8 | 63.4 | 72.3 | 78.2 |
| G rerun | 76.0% | 693 | 170 | 296 | 59.8% | (same samples) | 88.1 | 68.8 | 69.3 | 73.3 | 80.2 |
| Goe | 76.6% | 693 | 170 | 296 | 60.5% | (same samples) | 90.1 | 68.8 | 70.3 | 74.3 | 79.2 |
| FG | 73.8% | 757 | 196 | 305 | 60.0% | 85.8 / 90.3 / 90.3 | 88.1 | 63.5 | 67.3 | 69.3 | 80.2 |
| FGOE | 73.4% | 735 | 186 | 300 | 60.7% | 87.3 / 86.8 / 88.2 | 92.1 | 63.5 | 66.3 | 66.3 | 78.2 |

Paired exact McNemar (row run minus column run):

| | G | G rerun | Goe | FG |
|---|---|---|---|---|
| FG | −0.8%p, +25/−29, p=0.68 | −2.2%p, p=0.15 | −2.8%p, p=0.070 | – |
| FGOE | −1.2%p, +20/−26, p=0.46 | −2.6%p, p=0.079 | −3.2%p, +16/−32, p=0.029 | −0.4%p, +23/−25, p=0.89 |

- By front domain correctness (front v5 run 1: correct 460, wrong 40): correct-domain questions G 74.3, G rerun 75.7,
  Goe 76.1, FG 73.7, FGOE 73.3% (FG vs G +24/−27 p=0.78, FGOE vs G +19/−24 p=0.54); wrong-domain questions
  G 77.5, G rerun 80.0, Goe 82.5, FG 75.0, FGOE 75.0% (FG vs G +1/−2, FGOE vs G +1/−2, p=1.0).
- FGOE passages (300 questions, 5,584 chunks): wiki 59%; 2 questions without a domain (unfiltered).
- Field numbers (about 100 questions each) were not tested.

#### Reading (judgement, not a decision)

- Putting the front domain and concepts into G did not raise accuracy on dev; the point estimates are below G,
  G rerun and Goe, significant only for FGOE vs Goe. With one run each and reasoning noise of the size seen in 3.5
  (G vs T07/BUDGET within ±2%p), a small effect in either direction is not excluded.
- Both runs cut more samples than G (757 / 735 vs 693); the added system/user text may lengthen reasoning. Not tested.
- The loss is not concentrated on wrong-domain questions (40 questions, 1–3 discordant pairs each); on
  correct-domain questions the direction is the same as overall.
- Domain-filtered per-option passages (FGOE vs FG) showed no difference; this comparison mixes two sets of
  reasoning samples, unlike Goe vs G.

Dev comparisons added: FG, FGOE (2).
