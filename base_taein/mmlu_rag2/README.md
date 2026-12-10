# MMLU-Pro improved RAG, attempt 2

MMLU-Pro only (Ewha regulations excluded). Designed independently of attempt 1
(`../mmlu_improved/`) and of the team's BookRAG. Reused, not copied:

- dev/test split `../mmlu_improved/splits/split.csv` (dev 500 / test 1,477). **Everything below is dev.
  Test has not been used.**
- dev baselines (attempt 1, T=1.0, 3-vote): **B0 vote 67.2%**, B1-TW vote 63.8%.
- B1 indexes `../mmlu_b1/index/` (textbooks 173,301 chunks, wiki 988,535 chunks; 500 chars / overlap 100;
  solar-embedding-2) and B1 retrieval / prompt / parsing code.

Status (12/05): experiments in progress. **No final system chosen.**

## 1. Results summary (dev 500)

"G" = generation-only system without retrieval: B0 prompt, 3 reasoning samples (T=1.0) and the
salvage step below. Paired comparisons use exact McNemar tests on the same 500 questions.

| system | acc | vs B0 vote 67.2% | LLM calls / q (mean, max) |
|---|---:|---|---|
| B0 vote (reasoning none) | 67.2% | – | 3, 3 |
| reasoning low, vote only | 62.6% | +37/−60, p=0.025 | 3, 3 |
| reasoning medium, vote only | 61.6% | +33/−61, p=0.005 | 3, 3 |
| reasoning high, vote only | 61.0% | +34/−65, p=0.002 | 3, 3 |
| reasoning minimal, vote only | 64.2% | +20/−35, p=0.058 | 3, 3 |
| G: low + per-sample salvage | 74.6% | +54/−17, p<0.001 | 4.05, 5 |
| G: low + combined salvage (3 runs of the salvage step) | 74.6 / 76.0 / 76.2% | +55/−18, +62/−18, +61/−16; all p<0.001 | 3.59, 4 |
| G: medium + combined salvage | 72.8% | +51/−23, p=0.002 | 3.59, 4 |
| G: high + per-sample salvage | 72.8% | +50/−22, p=0.001 | 4.07, 5 |
| B1-TW context + medium + combined salvage | 71.8% | +55/−32, p=0.018 | 3.62, 4 |
| per-option passages in the salvage call (low) | 76.6% | +64/−17, p<0.001 | 3.59, 4 |
| HyDE passages in the salvage call (low) | 75.0% | +58/−19, p<0.001 | ≈4.2, 5 |
| HyDE passages in the reasoning calls + salvage (low) | 73.4% | +55/−24, p=0.001 | ≈4.6, 5 |
| 5th re-decision call on weak votes, with / without per-option passages (none) | 69.0 / 69.2% | +45/−36 / +37/−27 | 4.05, 5 |

Retrieval effect, measured against the matching run without retrieval (same effort, same salvage):

| retrieval use | with | without | paired |
|---|---:|---:|---|
| B1-TW top-5 in reasoning calls (medium) | 72.0% | 72.8% | +25/−29, p=0.68 |
| per-option passages in salvage call (low) | 76.6% | 76.0% (rerun) | +12/−9, p=0.66 |
| HyDE top-5 in salvage call (low) | 75.0% | 74.6 / 76.0 / 76.2% | – |
| HyDE top-5 in reasoning calls (low) | 73.4% | 74.6 / 76.0 / 76.2% | +25/−31 / +22/−35 / +20/−34 (p=0.50 / 0.11 / 0.08) |
| blind evidence filter, then context (best rule) | 72.8% (B1-TW) / 75.2% (HyDE) | 72.8% / 76.2% | +10/−10 / +6/−11 |

## 2. Common settings

- Model `solar-mini4-260922` for every call; `max_tokens` 4096 (reasoning tokens included).
- Answer calls: B0 system prompt (yeeun `LLM_ONLY_SYSTEM`, via `mmlu_b1/config.py`), user
  `Question:\n{prompt}\n\nValid options: ...`; with context, the B1 format (`Context: [1] ...`) and
  B1 passage sentence (`SYSTEM_B1`). T=1.0. Vote, tie rule, parsing and fallback as in `run_vote.py`.
- Salvage calls: same messages plus the cut reasoning; reasoning_effort none, T=1.0 (prompts in `salvage.py`).
- Judge calls (`evidence.py`) and HyDE calls (`retrieve_variants.py`): reasoning none, T=0.
- Retrieval: B1 indexes, cosine top-k over textbooks + wiki together.
- Logs (`logs/*.jsonl`) keep every sample with reasoning text, `finish_reason`, token usage; `*.meta.json`
  keep the git commit and settings of each run. All runs: API errors 0.
- Code commits (branch `wiseji`, not pushed): `f5db354`, `23affc3`, `c8efab9`, `6fcc93d`, `4c037d8`.
- Wall time: reasoning runs, 500 q × 3 samples with 8 workers, about 55–60 min (median ≈1 min per
  question); a salvage pass about 5–10 min. API cost was not checked for these runs.

## 3. Experiments and results

### 3.1 reasoning_effort (`run_gen.py`, `logs/run_g_effort_dev.sh`, 12/04 night)
API check: accepted values `none, minimal, low, medium, high, xhigh, max`.

| effort | vote acc | truncated samples | q with 3/3 truncated | untruncated sample acc vs B0 samples, same slots | median s/q |
|---|---:|---:|---:|---|---:|
| minimal | 64.2% | 14/1500 | – | 62.8 vs 63.1 | – |
| low | 62.6% | 693/1500 | 170 | 90.3 vs 83.1 | 55 |
| medium | 61.6% | 711/1500 | 172 | 90.1 vs 83.5 | 59 |
| high | 61.0% | 715/1500 | 181 | 89.6 vs 81.7 | 62 |

A truncated sample (finish_reason `length`) has no answer. Truncation is concentrated in law and
philosophy; inspected truncated tails are ongoing deliberation, not repetition.
Short-reasoning prompt (`--short`, medium, 1 sample on the 172 always-truncated questions):
154/172 still truncated.

### 3.2 Salvage: answer from the truncated reasoning (`salvage.py`, `analyze.py`)
Per-sample: one call per truncated sample, at most 2 per question (calls ≤ 5).
Combined (`--combined`): one call per question with all its truncated reasonings (calls ≤ 4).

| | low | medium | high |
|---|---:|---:|---:|
| per-sample salvage | 74.6% | 72.8% | 72.8% |
| salvage answer acc on truncated samples | 53.4% | 51.5% | 53.8% |
| combined, counted once | 74.6% | 72.8% | – |
| combined, counted once per truncated sample | 73.4% | 71.6% | – |

Combined salvage on low, repeated: first 74.6%, rerun 76.0% (vs first +13/−6, p=0.17),
reasoning minimal 76.2%, reasoning low 64.4% (214/296 salvage calls truncated again).
Offline reference (before salvage): filling truncated samples with reasoning-none answers from the
B0 log gave 68.8–69.8%.

### 3.3 Where G is wrong (low + combined salvage, first run)

| truncated samples | questions | G wrong |
|---|---:|---:|
| 0/3 | 204 | 12 (6%) |
| 1/3 | 69 | 13 (19%) |
| 2/3 | 57 | 13 (23%) |
| 3/3 | 170 | 89 (52%) |

Questions where finished samples disagree: 18.

### 3.4 D1 evidence rate (`evidence.py`, analysis only: the judge sees the gold answer)
Label per passage: 2 decisive, 1 on topic, 0 irrelevant. Judge: solar-mini4, none, T=0.

- B1-TW top-5, 150 dev questions (30 per field): any decisive 46.7% (business 30.0, history 46.7,
  law 56.7, philosophy 43.3, psychology 56.7); on topic 74.0%; decisive passages wiki 60, textbooks 34.
  G accuracy with / without a decisive passage: 82.9% / 67.5%. G wrong: 38, of which 12 with a
  decisive passage (8% of the 150).
- Manual check of 6 label-2 cases: 4–5 justified, 1 lenient.
- Retrieval variants on the 170 always-truncated questions (`retrieve_variants.py`, 5 passages each):

| variant | any decisive (170) | on G-wrong (~89) |
|---|---:|---:|
| whole prompt (B1) | 30.6% | 27.0% |
| stem only | 25.9% | 21.3% |
| per-option, top-5 by score | 35.5% | 32.6% |
| stem + last 1,500 chars of the truncated reasoning | 33.5% | 28.1% |
| top-3 widened with neighbouring chunks | 27.5% | 23.0% |
| HyDE (1 call; written passage as query) | 45.0% | 43.2% |

Two HyDE generations for the same questions share 69% of their passages.

- Larger k for HyDE (`hyde_topk.py`, `logs/run_d1_hyde_k20.sh`, 12/05): saved HyDE queries of the table
  above (no new HyDE call), top-20 re-retrieved, judged in groups of 5 (680 judge calls, 1 unparsed).
  Re-embedding changed top-5 on 16/170 questions, so ranks 1–5 were judged again.
  "Up to k" = any decisive passage among ranks 1..k.

| k | any decisive (170) | on G-wrong (89) | decisive in this rank group alone (170) |
|---:|---:|---:|---:|
| 5 | 37.6% | 33.7% | 37.6% (ranks 1–5) |
| 10 | 49.4% | 47.2% | 26.6% (6–10) |
| 15 | 57.1% | 53.9% | 28.8% (11–15) |
| 20 | 66.5% | 65.2% | 30.6% (16–20) |

  Judge repeatability: ranks 1–5 were the same passages on 154/170 questions, yet the rate is 37.6% here
  vs 45.0% in the earlier judgment. On-topic but not decisive (label 1 at best) per group: 64–74%.
  No accuracy run with k > 5 was made; every single-query retrieval in attempts 1 and 2 used k=5.

### 3.5 Using retrieved passages
- B1-TW top-5 in the 3 reasoning calls (medium) + per-sample salvage: 72.0% vs 72.8% without (+25/−29, p=0.68);
  + combined salvage: 71.8% vs 72.8% (+23/−28, p=0.58).
  By field (with / without): business 87.1/86.1, history 61.5/64.6, law 64.4/65.3,
  philosophy 69.3/71.3, psychology 77.2/76.2. Truncated 746/1500 (vs 711).
- 5th re-decision call on the 231 weak-vote questions (fewer than two finished samples agree;
  `option_compare.py`): per-option passages (top-2 per option) or none, one call that replaces the vote.

| variant | acc | vs G 74.6% |
|---|---:|---|
| passages, reasoning none | 69.0% | +13/−41 |
| no passages, reasoning none | 69.2% | +12/−39 |
| passages, reasoning low | 74.8% | +1/−0 (206/231 truncated, vote kept) |
| no passages, reasoning low | 74.6% | +0/−0 (201/231 truncated) |

- Per-option passages in the combined salvage call (0 extra calls): 76.6%.
- HyDE top-5 in the combined salvage call (296 questions with any truncation): 75.0%. On the 76 hard
  questions where the judge had found a decisive HyDE passage: 52.6% vs 50.0–59.2% without passages.
  Inspected failures: decisive chunk absent after HyDE regeneration; lenient judge; salvage answer
  misreading the question with the passage present.
- HyDE top-5 in the 3 reasoning calls (low) + salvage (`logs/run_hyde_rag_dev.sh`): 73.4%;
  truncated 703/1500. By field (HyDE / mean of the 3 G runs): business 92.1/89.1, history 64.6/69.4,
  law 61.4/67.0, philosophy 70.3/72.9, psychology 78.2/79.2.

### 3.6 Blind evidence filter + routing (`evidence.py --blind`)
The judge sees question and passages, not the answer (a step a system could run, 1 call).
Labels decisive: 64.6% of dev questions (HyDE passages), 60.7% (B1-TW). Against the gold-aware
judge (B1-TW, 150 q): precision 68%, recall 86%.
Offline routing: filter says decisive → answer of the run with context, else the run without
(same effort, combined salvage). B1-TW/medium fits 5 calls; HyDE/low needs 6 (reference only).
Rules fixed before looking: any passage 2 / at least two 2s / top-1 is 2.

| pair | no context | always context | any 2 | ≥2 × 2 | top-1 = 2 |
|---|---:|---:|---:|---:|---:|
| B1-TW, medium | 72.8 | 71.8 | 71.6 | 72.8 | 71.8 |
| HyDE, low (G first / rerun / minimal) | 74.6 / 76.0 / 76.2 | 73.4 | 73.4–74.6 | 74.0–75.2 | 73.0–74.4 |

History under routing: B1-TW 64.6–66.7 vs 67.7 without context; HyDE 65.6–67.7 vs 68.8–69.8.

### 3.7 KB pruning check: is the harm of B1-TW context concentrated in some documents? (`doc_harm.py`)
Offline, no API call. Attempt-1 dev logs: B0 vote vs B1-TW vote (reasoning none) at T = 0 / 0.7 / 1.0.
Harm = B0 right and B1-TW wrong; help = the reverse; a document's net harm sums harm − help over the
three T pairs and the dev questions whose top-5 contains it.

- Harm / help per T pair: 57/37, 40/33, 54/37.
- 843 distinct documents in the dev top-5 (T=1.0); 632 of them appear for one question only,
  41 for five or more.
- Net harm per appearance: wiki +0.117 (799 documents, 1,047 appearances), textbooks +0.107
  (44 documents, 568 appearances).
- Largest net harm: whole textbooks, which are one document each (Introduction to Philosophy +12
  over 30 questions; Western Civilization Vol. 1 +7 over 6; Principles of Marketing +6 over 17);
  the largest for a wiki article is +5.
- Test questions (B1-TW 1,977 run, retrieved documents only): 41.9% of their wiki passages come
  from documents that appear in the dev top-5.
- Reference-list or number-table-like passages (regex heuristic): 61/2,500 dev passages (textbooks 50, wiki 11).
- Related earlier results: B1-T 62.0% and B1-W 63.3% vs B1-TW 64.0% (1,977 q); the team's
  wiki filtered 62.2% vs full 62.9%.

### 3.8 KB addition check: where G fails, by MMLU-Pro source subject (`src_breakdown.py`)
Offline, no API call. `results/mmlu_pro_src.csv` maps our question_ids to the `src` field of the
public MMLU-Pro test set (all 1,977 match; analysis only, not used for retrieval or answering).
Motivation: the MMLU paper's subject list suggests adding documents for uncovered subjects.

- 1,977 questions: business = stemez-Business 277, theoremQA-Finance 42, MMLU 81 (marketing 43,
  business_ethics 20, management 18); psychology = stemez-Psychology 157, MMLU 243;
  law = professional_law 368, international_law 20, jurisprudence 12; philosophy = 5 MMLU subjects
  (no moral_scenarios); history = 4 MMLU subjects (prehistory 141).
- Dev, G (low + combined salvage, 74.6%, 127 wrong) by src; D1 = any decisive passage in HyDE top-20
  on the 170 all-truncated questions (lenient upper bound, 3.4):

| src | dev n | B0 vote | B1-TW vote | G | G wrong | all 3 truncated | D1 (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| professional_law | 88 | 56% | 58% | 61% | 34 | 73% | 83% (64) |
| professional_psychology | 41 | 63% | 63% | 68% | 13 | 27% | 45% (11) |
| moral_disputes | 28 | 50% | 50% | 57% | 12 | 57% | 56% (16) |
| hs_us_history | 29 | 62% | 52% | 62% | 11 | 24% | 86% (7) |
| philosophy | 24 | 54% | 42% | 62% | 9 | 46% | 73% (11) |
| hs_european_history | 16 | 31% | 31% | 50% | 8 | 50% | 62% (8) |
| prehistory | 33 | 67% | 52% | 79% | 7 | 30% | 30% (10) |
| stemez-Business | 68 | 87% | 82% | 90% | 7 | 18% | 25% (12) |
| others (12 src) | 173 | | | | 26 | | |

## 4. Interpretation (judgments, not final)

- The gain over B0 comes from generation: reasoning helps on finished samples, and salvage turns
  truncated reasoning into answers. The low/medium/high differences are within dev noise; the gain
  over B0 vote (≈+6 to +9%p) holds in every variant.
- The combined salvage step alone varies by ≈1.5%p between runs; differences of that size are not effects.
- Retrieval quality and accuracy diverge: HyDE raises the decisive-evidence rate on G's wrong answers
  from 27% to 43%, but no way of passing passages tried so far beats the run without them. Law and
  history are repeatedly lower with context (same direction as the attempt-1 history analysis).
- Likely reasons (not verified): the decision call that receives passages either reasons too little
  (none) or gets truncated (low); passages judged decisive are often already known to the model.
- The D1 judge is lenient (manual check; blind-filter precision 68%), so D1 rates are upper bounds.
- Larger k (3.4): recall of decisive passages grows with k, but beyond rank 5 every group of 5 is
  about equally "decisive" (27–31%), so the ranking carries little signal there and the union over
  groups accumulates lenient labels; the k=20 figure overstates recall. Each extra group also adds
  mostly on-topic, non-decisive passages, the kind attempt 1 found misleading. Since no way of passing
  top-5 passages has helped yet, k=10 is a low-priority candidate (0 extra calls).
- KB pruning (3.7): not supported. Harm is spread over many documents, wiki and textbooks harm at
  the same rate per appearance, the top "harmful" documents are whole textbooks (removing one removes
  a field's textbook KB), and dev-chosen documents cover under half of test retrieval. Coarse KB
  reductions (T only, W only, wiki filtered) were already lower. Under reasoning, naive context costs
  little (3.5: 72.0 vs 72.8%), so there is little harm left to remove. Cleaning reference lists
  touches about 2% of passages.
- KB addition (3.8): not now. The largest error group (professional_law, 34/127) already has decisive
  passages in the KB for most hard questions (D1 83%, upper bound), and retrieval did not help there
  (B1-TW 58 vs B0 56%), so the bottleneck is truncation and use of evidence, not coverage. Low D1 is
  limited to prehistory and professional_psychology (20 G-wrong dev questions, at most +4%p if all were
  fixed); stemez-Business is calculation, where documents matter less. Revisit only if BookRAG shows
  that retrieved evidence turns into accuracy; then a narrow Wikipedia addition for those two subjects
  is the cheapest option (same API, no new rights review).

## 5. Not tried / open
- Passing only the passages a blind judge marks decisive (routing above passed all five).
- Accuracy with k > 5 (e.g. HyDE top-10 in the reasoning calls); only D1 was measured (3.4).
- Option shuffling + vote; program-of-thought for calculations; BM25 hybrid; KB routing;
  structure-based re-chunking; D2 error typing.
- Test-set evaluation (to be run once, at the end).
- Number of dev configurations compared so far in attempt 2: about 30 (including offline
  combinations). Report together with attempt 1 when stating dev results.

## 6. Files
| file | role |
|---|---|
| `run_gen.py` | B0/B1 vote with reasoning_effort; `--hits-from`, `--short`, `--qids` |
| `salvage.py` | answer from truncated reasoning; `--combined`, `--option-evidence`, `--hits-file`, `--effort`, `--tag` |
| `analyze.py` | votes within the call limit, paired comparison with B0 vote |
| `option_compare.py` | per-option retrieval (cached) and 5th re-decision call |
| `retrieve_variants.py` | retrieval variants (full, stem, option, rtail, nbr, hyde) |
| `evidence.py` | D1 judge (gold-aware) and blind filter (`--blind`) |
| `src_breakdown.py`, `results/mmlu_pro_src.csv` | dev accuracy and D1 by MMLU-Pro source subject (3.8) |
| `hyde_topk.py` | top-20 for saved HyDE queries, rank groups for D1 at larger k |
| `doc_harm.py` | offline KB pruning check (harm per retrieved document, attempt-1 logs) |
| `logs/run_*.sh` / `.out` | exact commands and console output of each run |
| `results/*.csv` | `question_id,responses` of the vote-only runs |
