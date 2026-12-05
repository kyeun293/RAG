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
