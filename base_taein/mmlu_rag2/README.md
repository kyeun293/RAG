# MMLU-Pro improved RAG, attempt 2

MMLU-Pro only (Ewha regulations excluded). Designed independently of attempt 1
(`../mmlu_improved/`) and of the team's BookRAG, but it reuses:

- the dev/test split `../mmlu_improved/splits/split.csv` (dev 500 / test 1,477; test is used once, at the end),
- the dev baselines: B0 3-vote T=1.0 **67.2%**, B1-TW 3-vote T=1.0 63.8%,
- the B1 indexes (`../mmlu_b1/index/`) and retrieval/prompt/parsing code (imported, not copied).

Selection rule: if no retrieval method beats G* (the best generation-only B0 vote) on dev,
MMLU uses G* without retrieval. Gains from generation changes are not reported as retrieval gains.

## Stages

0. Diagnostics: evidence rate of retrieved chunks (D1), error types of the B0 vote (D2), API checks (D3).
1. Generation only → G*: reasoning_effort, option shuffling + vote, program-of-thought for calculations.
2. How context is used (on G*): evidence filter, CRITIC-style verification, candidate narrowing + per-option retrieval.
3. Retrieval quality (only if stage 2 shows context can help): small-to-big, MMR/top-k, BM25 hybrid, KB routing, query rewriting/HyDE.

Budget: 3 vote calls + at most 2 more per question (assignment limit 5).

## Stage 1: reasoning_effort (`run_gen.py`)

B0 prompt and vote of `run_vote.py`; only `reasoning_effort` changes. Logs keep reasoning text,
`finish_reason` and token usage per sample.

API check (12/04): accepted values are `none, minimal, low, medium, high, xhigh, max`.
Reasoning tokens are part of `completion_tokens`, so they share the 4096 limit.
Smoke test, 8 dev questions × 3 samples, T=1.0:

| effort | truncated (finish=length) | median completion tokens |
|---|---:|---:|
| minimal | 0/24 | 191 |
| low | 10/24 | 2,952 |
| medium | 10/24 | 2,841 |
| high | 12/24 | 4,096 |

A truncated sample has no answer. Dev runs (500 × 3, T=1.0, 12/04 night, `logs/run_g_effort_dev.sh`,
errors 0 in all runs). Paired comparison with the dev B0 vote (T=1.0, reasoning none) 67.2%:

| effort | vote acc | vs B0 vote (+/−, exact p) | truncated samples | q with 3/3 truncated | untruncated sample acc vs B0 samples in same slots | median s/q |
|---|---:|---|---:|---:|---|---:|
| minimal | 64.2% | +20/−35, p=0.058 | 14/1500 | – | 62.8 vs 63.1 | – |
| low | 62.6% | +37/−60, p=0.025 | 693/1500 | 170 | 90.3 vs 83.1 | 55 |
| medium | 61.6% | +33/−61, p=0.005 | 711/1500 | 172 | 90.1 vs 83.5 | 59 |
| high | 61.0% | +34/−65, p=0.002 | 715/1500 | 181 | 89.6 vs 81.7 | 62 |

- Reasoning helps where it finishes (+6–8%p over B0 samples on the same slots, a selection of easier
  questions for both), but about 47% of samples hit 4096 and give no answer. Truncation is per question
  (170–181 questions truncated in all 3 samples), concentrated in law and philosophy. Truncated
  reasoning tails are ongoing deliberation, not repetition loops.
- minimal is not better than none (−3.0%p).
- Offline, within the 5-call limit: 3 reasoning samples, and each truncated one replaced by a
  reasoning-none sample (taken from the B0 log) while calls ≤ 5 (mean ≈4.1 calls):
  low 68.8% (+24/−16, p=0.27), **medium 69.8% (+25/−12, p=0.047)**, high 68.8% (+21/−13, p=0.23).
  With 2 reasoning samples first: 68.6 / 69.2 / 69.2%. Caveat: the fill samples come from the same B0
  run as the baseline, and wall time is about 1 min per question.
### Salvage: answer from the truncated reasoning (`salvage.py`, 12/05)

For each truncated sample, one reasoning-none call gets the same messages plus the cut reasoning
and is asked for the final answer. At most 5 − 3 = 2 salvage calls per question (sample order);
a third truncated sample then has no vote. All answers are fresh calls (no reuse of the B0 baseline run).
Combined with `analyze.py`:

| effort | salvage answer acc (truncated samples) | vote acc | vs B0 vote 67.2% (+/−, p) | calls mean |
|---|---:|---:|---|---:|
| low | 53.4% (693) | **74.6%** | +54/−17, p<0.001 | 4.05 |
| medium | 51.5% (711) | 72.8% | +51/−23, p=0.002 | 4.08 |
| high | 53.8% (715) | 72.8% | +50/−22, p=0.001 | 4.07 |

By field (low): business 91.1, history 64.6, law 65.3, philosophy 71.3, psychology 80.2
(B0 vote: see `../mmlu_improved/README.md`). The three efforts differ by less than the dev noise;
the gain over B0 is consistent. Salvage beats filling with reasoning-none answers (offline 68.8–69.8%).

Short-reasoning prompt (`--short`, medium, 1 sample on the 172 questions truncated 3/3): still
154/172 truncated, so the prompt does not shorten reasoning. Dropped.

### Reasoning + retrieved context (12/05, `logs/run_rag_medium_dev.sh`)

Same as G-medium (reasoning medium, 3 samples, T=1.0, salvage) but with the B1-TW context
(top-5 textbooks + wiki, whole prompt as query; passages reused from
`../mmlu_improved/logs/b1tw_vote_t10_dev.jsonl`, B1 system prompt). 0 extra calls.

| | vote acc | vs G-medium + salvage 72.8% | truncated | calls mean |
|---|---:|---|---:|---:|
| RAG-TW + reasoning medium + salvage | 72.0% | +25/−29, p=0.68 | 746/1500 | 4.12 |

By field (RAG vs G): business 87.1/86.1, history 61.5/64.6, law 64.4/65.3, philosophy 69.3/71.3,
psychology 77.2/76.2. On slots untruncated in both runs (627), sample acc 93.5 vs 92.8.
With reasoning, naive context no longer costs much (attempt 1 without reasoning: −3.4%p), but it does
not help either; history is again the field where it is lowest.

## Stage 2 (12/05): one salvage call, D1 evidence, per-option retrieval

### Combined salvage (`salvage.py --combined`)
One call per question shows all of its truncated reasonings at once (max 4 calls instead of 5).
Its answer counted once (`all-one`) matches per-sample salvage: low 74.6% (3.59 calls),
medium 72.8%, RAG-TW medium 71.8%. Counting it once per truncated sample (`all-rep`) is ~1%p lower.
A repeated run without changes (`_rerun`) gave 76.0% on low: **run-to-run noise of this step alone is ~1.4%p**.

### D1 evidence rate (`evidence.py`, analysis only, uses the gold answer)
150 dev questions (30 per field), B1-TW top-5, solar-mini4 judge (none, T=0). Any decisive passage
(label 2): 46.7% (business 30, history 46.7, law 56.7, philosophy 43.3, psychology 56.7); on topic 74%.
Decisive passages: wiki 60, textbooks 34. Spot check of 6 label-2 cases: 4–5 justified, 1 lenient.
Decisive evidence sits mostly on questions the model already gets right: G (low + salvage) is
82.9% with vs 67.5% without; of G's 38 wrong answers in the sample, 12 (8% of questions) had a
decisive passage, an upper bound for current retrieval.

### Where G is wrong
G (low + combined salvage) by truncated samples: 0/3: 204 q, 6% wrong; 1/3: 69 q, 19%;
2/3: 57 q, 23%; **3/3: 170 q, 52% wrong (89 of 127 errors)**. Split votes among finished samples
are rare (18 q), so candidate narrowing among votes has little to act on.

### 5th call on weak votes (`option_compare.py`)
Weak vote = fewer than two finished samples agree (231 q). For every option, "stem + option"
retrieves top-2 passages (textbooks + wiki). One more call re-decides; its answer replaces the vote.

| variant | acc | vs G 74.6% | note |
|---|---:|---|---|
| ev-none (passages, reasoning none) | 69.0% | +13/−41 | |
| noev-none (no passages) | 69.2% | +12/−39 | |
| ev-low | 74.8% | +1/−0 | 206/231 truncated → vote kept |
| noev-low | 74.6% | +0/−0 | 201/231 truncated |

A reasoning-none re-decision is worse than the salvage answer it replaces; passages change nothing.

### Per-option passages inside the combined salvage call (0 extra calls)

| low, combined salvage | acc | paired |
|---|---:|---|
| first run, no passages | 74.6% | |
| rerun, no passages | 76.0% | vs first +13/−6, p=0.17 |
| with per-option passages | 76.6% | vs rerun +12/−9, p=0.66; vs first +16/−6, p=0.052 |

Passages may add ~1%p at most; not distinguishable from run-to-run noise on dev.

## Stage 3 (12/05): hard questions and retrieval quality

### Effort of the combined salvage call (low G log)
none 74.6% (rerun 76.0%), minimal 76.2% (1/296 cut), low 64.4% (214/296 cut, so no answer).
The salvage call must not reason long; none and minimal are the same within noise.

### Retrieval variants, D1 on the 170 questions with all 3 samples truncated (`retrieve_variants.py`)
5 passages each (textbooks + wiki), judged with the gold answer (`evidence.py --qids`).

| variant | any decisive (170) | on G-wrong questions (~89) |
|---|---:|---:|
| full prompt (B1) | 30.6% | 27.0% |
| stem only | 25.9% | 21.3% |
| per-option (top by score) | 35.5% | 32.6% |
| stem + tail of truncated reasoning | 33.5% | 28.1% |
| top-3 widened with neighbours | 27.5% | 23.0% |
| **HyDE (1 call, passage without the answer)** | **45.0%** | **43.2%** |

### HyDE passages in the combined salvage call
296 questions with any truncation: HyDE (1 call) → top-5 → combined salvage with them (B1 format).
75.0% (calls: 3 + HyDE + salvage, mean ≈4.2, max 5), same as salvage without passages
(74.6 / 76.0 / 76.2%). On the 76 hard questions where the judge found a decisive HyDE passage,
salvage with passages 52.6% vs 50.0–59.2% without. Two HyDE generations share only 69% of
their passages. Inspected failures: decisive chunk missing after regeneration, lenient judge,
and the reasoning-none salvage call misreading the question despite the passage.
Retrieval quality improved, but a reasoning-none decision does not use the evidence.

### HyDE passages in the reasoning calls (`logs/run_hyde_rag_dev.sh`)
HyDE (1 call, all 500 dev) → top-5 textbooks + wiki as B1 context of the 3 reasoning-low calls →
combined salvage (context included). Max 5 calls (HyDE + 3 + 1), mean ≈4.6.
Truncated 703/1500 (no change). Vote 73.4%: vs G runs without retrieval 74.6 / 76.0 / 76.2%
→ +25/−31 (p=0.50), +22/−35 (p=0.11), +20/−34 (p=0.08). By field (HyDE vs mean of the 3 G runs):
business 92.1/89.1, history 64.6/69.4, law 61.4/67.0, philosophy 70.3/72.9, psychology 78.2/79.2.
Better retrieval (D1) does not turn into accuracy here either; law and history are lower with context.

### Evidence filter: use context only when a blind judge finds decisive passages (12/05)
`evidence.py --blind`: one call per question, the judge sees question + passages but not the answer
(this is a step a system could run). Labels "decisive" on 64.6% (HyDE) / 60.7% (B1-TW) of dev questions.
Against the gold-aware judge (B1-TW, 150 q): precision 68%, recall 86%.

Offline routing with existing runs: if the filter finds decisive passages, take the answer of the
run with context, otherwise the run without context (same effort, both with combined salvage).
B1-TW pairs with medium (filter + 3 + salvage = 5 calls); HyDE pairs with low (6 calls: over the
limit, reference only). Rules fixed in advance: any passage labelled 2 / at least two / top-1.

| pair | no context | always context | any 2 | ≥2 × 2 | top-1 = 2 |
|---|---:|---:|---:|---:|---:|
| B1-TW, medium | 72.8 | 71.8 | 71.6 | 72.8 | 71.8 |
| HyDE, low (vs G first / rerun / minimal) | 74.6 / 76.0 / 76.2 | 73.4 | 73.4 | 74.0 | 73.0 |

Routing brings accuracy back toward no-context but never above it. On the routed questions
context still loses more than it wins (e.g. B1-TW any-2: +13/−19; HyDE top-1 vs rerun +3/−13).
History stays lower than without context under every rule (B1-TW 64.6–66.7 vs 67.7;
HyDE 65.6–67.7 vs 68.8–69.8). Choosing questions by a blind judge does not prevent the loss in
law and history. (Not tested: passing only the judged passages instead of all five.)
