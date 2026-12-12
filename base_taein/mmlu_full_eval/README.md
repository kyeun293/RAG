# MMLU-Pro full evaluation: G, G-min, Goe, E

Four dev candidates run once on all 1,977 MMLU-Pro questions (`../data/mmlu_pro_subset.csv`) plus the 13
MMLU questions of the official `course/test_samples.csv` (rows 13–25; rows 1–12 are Ewha questions, not
handled here). Decided 12/12 by the user: candidates 1–4, low-overlap schedule. The dev/test "test once"
rule of `../mmlu_improved/` is not applied here; results are reported for all 1,977 and separately for
dev 500 (used to choose the candidates) and test 1,477.

## Systems

All four share one set of reasoning samples, so they differ only in the last (salvage) call and are
compared paired on the same samples (as on dev). Code is imported unchanged from `../mmlu_rag2/`,
`../mmlu_bookrag_c4/`, `../mmlu_bookrag_plus/`.

| system | agent calls (≤ 4) | dev 500 |
|---|---|---:|
| G | 3 reasoning (solar-mini4, reasoning low, T=1.0, max_tokens 4096, B0 prompt) + 1 combined salvage call for cut-off samples (reasoning none, T=1.0); vote all-one | 74.6% (rerun 76.0%) |
| G-min | G with the salvage call at reasoning minimal | 76.2% |
| Goe | G + B1 per-option passages (stem + one option, top 2 each, textbooks + wiki) in the salvage call | 76.6% |
| E | G + BookRAG-TW v2 per-option passages (front v5 plan, concepts kept, variant a) in the salvage call | 75.6% |

With the front call (front v5, `../mmlu_bookrag_c4/front.py`) every system is at most 5 calls; only E uses
the front output. The front is run for all questions anyway (needed by E; it also gives the front domain
accuracy on held-out questions).

## Files

| file | role |
|---|---|
| `make_input.py` | `data/full_ts13.csv` (1,990 rows: 1,977 + 13 samples with ids `row-0013`…`row-0025`, category `sample`), `data/smoke.csv` (20 rows) |
| `with_input.py` | runs an unchanged script on that CSV: redirects its read of `mmlu_pro_subset.csv`, and normalizes option lines (U+2028, leading space) before `option_compare.split_options`. Without it, 3 of the 13 samples (row-0015, 0016, 0020) get 0 options for per-option retrieval. `--check`: on the 1,977 questions the normalized split equals the original; for all 1,990 the options equal the valid letters |
| `b1_option_hits.py` | B1 per-option passages for all questions in advance (Goe cache `logs/<run>/g.option_hits.jsonl`) |
| `check.py` | completeness checks between stages |
| `run_full.sh` | the whole run (below) |
| `report.py` | accuracy (all / dev / test / samples / category), truncation, salvage, calls, paired McNemar between systems and vs existing B0 / B1-TW 1,977 runs; `results/<run>/<system>_mmlu1977.csv`, `<system>_samples13.csv` (`question_id,responses`), `per_question.csv` |

## Schedule (`run_full.sh`)

1. front v5 alone (5 workers; short calls reach the 100 RPM limit, so nothing else runs).
2. G reasoning (14 workers) in the background; meanwhile, one after the other, the embedding-only B1
   per-option retrieval and BookRAG per-option retrieval (4 threads).
3. Salvage calls one at a time (8 workers each): G, Goe, E (`e_g.jsonl` = copy of `g.jsonl`, so its
   per-option cache is separate), G-min.
4. `report.py` → `logs/<run>/report.out`.

Every stage runs with `--resume` and is retried (up to 4 tries, 90 s apart) until `check.py` finds every
question done; the script can be started again after an interruption. A stage that stays incomplete
skips only the stages that depend on it.

```
cd base_taein/mmlu_full_eval
setsid nohup bash run_full.sh full > logs/run_full.out 2>&1 < /dev/null &
```

Estimated wall time: front ~30 min, reasoning ~2–2.5 h, salvage 4 × 15–20 min, about 4–4.5 h total.

## Results (run `full`, 12/12 04:53–08:03, objective)

Full output: `logs/full/report.out`; stage log `logs/run_full.out`. Code at commit `27b269b5` + this folder
(uncommitted at run time, committed afterwards without changes to the code). A smoke run (20 questions,
`logs/smoke/`, not committed) was a pipeline check only.

Run: front 1,990/1,990 (0 errors after retries, no domain 17); reasoning 1,990 questions, 0 errors, 5,970 samples,
2,684 cut off (45%; dev G 46%), 672 questions with all 3 cut; vote-only accuracy 61.4% (1,990). Salvage calls
needed and answered: 1,113 per system. E: 1 salvage call failed with 429 and was repeated by the retry (only
that question). Unparsed salvage answers 1–2 per system; questions with no vote (→ "A") 1–2.
Agent calls mean 3.56, max 4 (+1 front = max 5).

| system | 1,977 | dev 500 | test 1,477 | 13 samples | busi | hist | law | phil | psyc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G | 74.7% | 73.6% | 75.0% | 69.2% | 86.5 | 69.8 | 63.5 | 72.5 | 80.8 |
| G-min | 74.8% | 73.6% | 75.2% | 61.5% | 87.8 | 69.0 | 63.2 | 74.0 | 79.8 |
| Goe | 75.0% | 74.4% | 75.2% | 61.5% | 87.0 | 69.0 | 65.0 | 73.2 | 80.2 |
| E | 74.9% | 74.0% | 75.2% | 69.2% | 87.5 | 70.3 | 63.5 | 72.5 | 80.2 |
| B0 (existing, yeeun) / rerun | 65.5 / 65.5% | | 66.0 / 65.9% | | | | | | |
| B1-TW (existing) | 64.0% | | 64.5% | | | | | | |

Paired exact McNemar on 1,977 (test 1,477 in brackets):
- Between the four systems: every difference ≤ 0.3%p, p ≥ 0.55 (test: ≤ 0.2%p, p ≥ 0.79). G vs Goe −0.3%p +32/−38
  p=0.55; G vs E −0.2%p +30/−34 p=0.71; G vs G-min −0.2%p +34/−37 p=0.81; Goe vs E +0.1%p p=0.91.
- Each system vs B0: +9.2 to +9.5%p, p<0.001 (test +9.0 to +9.3%p); vs B1-TW: +10.6 to +10.9%p, p<0.001.
- Dev 500 in this run: G 73.6% (earlier dev runs 74.6 / 76.0%), Goe 74.4% (earlier 76.6%), E 74.0% (75.6%),
  G-min 73.6% (76.2%); between systems p ≥ 0.45.

95% CI of the paired difference vs G (normal approximation, computed from `per_question.csv`):

| | 1,977 | test 1,477 | dev 500 |
|---|---|---|---|
| Goe − G | +0.3%p [−0.5, +1.1] | +0.1%p [−0.8, +1.1] | +0.8%p [−0.8, +2.4] |
| E − G | +0.2%p [−0.6, +1.0] | +0.1%p [−0.8, +1.1] | +0.4%p [−0.8, +1.6] |

Of the 1,113 questions that needed the salvage call, 64–84 changed correctness between any two
systems (paired counts in `logs/full/report.out`).

Accuracy by domain, all 1,990 (1,977 + 13 samples):

| system | business (402) | history (382) | law (403) | philosophy (401) | psychology (402) | all |
|---|---:|---:|---:|---:|---:|---:|
| G | 86.3 | 69.6 | 63.5 | 72.6 | 80.8 | 74.6 |
| G-min | 87.6 | 68.8 | 63.0 | 74.1 | 79.9 | 74.7 |
| Goe | 86.8 | 68.8 | 64.8 | 73.3 | 80.3 | 74.9 |
| E | 87.3 | 70.2 | 63.5 | 72.6 | 80.3 | 74.8 |

13 samples by domain (correct / n). `test_samples.csv` has no domain column; the domain is the front v5
prediction, which agreed with a manual reading for all 13 (row-0025, legal positivism, counted as law as
jurisprudence is in MMLU-Pro law; rows 0014/0015/0023/0024, prehistory, as history):

| system | business (2) | history (5) | law (3) | philosophy (1) | psychology (2) | all |
|---|---:|---:|---:|---:|---:|---:|
| G | 1 | 3 | 2 | 1 | 2 | 9 (69.2%) |
| G-min | 1 | 3 | 1 | 1 | 2 | 8 (61.5%) |
| Goe | 1 | 3 | 1 | 1 | 2 | 8 (61.5%) |
| E | 1 | 3 | 2 | 1 | 2 | 9 (69.2%) |

The systems differ on the samples in one law question only. Domain differences between systems were not
tested.

Front output: run for all questions and counted in the call budget, but used only by E (BookRAG per-option
retrieval plan). In G, G-min and Goe the front call does not affect the answer; with it the mean is 4.56
calls per question.

## Interpretation (judgement, not verified)

- The four systems are not distinguished by this run. The CIs leave open a gain of about 1%p or a loss of
  about 0.5–0.8%p from per-option passages in the salvage call; "no effect" is not what the data show,
  only "no detected difference". One reason the differences are small may be that the systems differ in one
  call that matters for about 56% of the questions and changes the outcome of about 3–4% of all questions.
- The dev order (Goe 76.6% highest) did not reappear; in this run every system's dev accuracy was 1.0–2.6%p
  below its earlier dev runs (G 1.0 / 2.4, Goe 2.2, E 1.6, G-min 2.6%p). This is consistent with run-to-run variation plus selecting the best of many
  dev runs, but other causes (e.g. a different API state on the day) are not excluded.
- The gap to B0 remains on test 1,477 (+9.0 to +9.3%p, p<0.001), questions not used to choose the
  candidates, so the reasoning + salvage structure seems to carry over beyond dev. This gap comes from the generation side shared by
  all four systems, not from retrieval.
- Law (63–65%) and history (69–70%) stay lowest in all systems, as on dev. Whether any system helps a
  particular domain cannot be read from these numbers (differences ≤ 1.8%p, untested, ~400 questions each).
- The 13 samples are too few to compare systems (one question = 7.7%p).

## Notes

- `run_gen.py --resume` rewrites `g.meta.json` on every try (as noted in `../mmlu_bookrag_c4/README.md`).
- The vote-only CSV `results/<run>/g.csv` written by `run_gen.py` is the 3-sample vote, not a system output.
- Committed logs: `g.jsonl` only as `g.jsonl.gz` (64 MB → 15 MB). `e_g.jsonl` is a byte copy of `g.jsonl`;
  the retrieval caches (`*.option_hits.jsonl`, `optret_a.jsonl`, 140 MB together) are not committed (rebuilt by
  steps 2a/2b with embedding calls only). To rerun `report.py`: `gunzip -k g.jsonl.gz; cp g.jsonl e_g.jsonl`.
