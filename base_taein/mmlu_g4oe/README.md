# MMLU-Pro G4oe: Goe의 풀이 3회 → 4회 (12/12)

`../mmlu_full_eval/`의 Goe(reasoning low 3회 + B1 선택지별 근거를 넣은 합친 salvage 1회)에서 reasoning 샘플만 4개로 늘린 구성이다(사용자 결정 12/12). 근거 없는 대응 구성 G4도 같은 샘플로 함께 실행한다.

## 호출 수

- G4oe·G4: reasoning 4회 + 합친 salvage 최대 1회(샘플이 하나라도 잘린 문항만) = **문항당 최대 5회**. front 호출은 붙이지 않는다(붙이면 6회로 한도 초과).
- B1 선택지별 검색은 임베딩 + 비LLM 검색이라 호출 수에 들어가지 않는다. 이번 실행은 검색 캐시를 재사용해 새 임베딩도 없다.
- API 재시도(`run_gen.chat`, 429 등 실패 요청)는 기존 실행과 같이 `api_attempts`로 기록만 한다.
- 학칙과 통합할 때 유형 판별에 LLM 호출을 쓰면 한도를 넘는다. 공식 샘플 25문항에서는 학칙 12문항만 한글을 포함하므로, 호출 없는 판별(문자 기반 등)을 쓸 수 있는지 통합 때 확인해야 한다.

## 기존 G4(`../mmlu_baselines/` 3절)와 다른 점

| 항목 | 기존 G4 (dev) | 이번 G4 / G4oe (full) |
|---|---|---|
| 샘플 1~3 | 12/05 dev G 샘플(`mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl`) | 전체 평가 샘플(`mmlu_full_eval/logs/full/g.jsonl`, 12/12 새벽), G·G-min·Goe·E와 공유 |
| 문항 | dev 500 | 1,977 + 공식 샘플 MMLU 13 (dev·test는 부분집합으로 보고) |
| salvage 근거 | 없음 | G4: 없음, G4oe: Goe와 같은 B1 선택지별 근거(top 2, 교재+Wiki, 검색 캐시 복사) |
| 입력 처리 | `mmlu_pro_subset.csv` | `with_input.py`로 `full_ts13.csv`를 읽고 선택지 줄 정규화(샘플 3문항) |
| 대응 비교 | G, G 재실행 | G4oe 대 Goe(4번째 샘플 효과), G4oe 대 G4(근거 효과), G, E, G-min, B0, B1-TW |

그 밖의 설정(prompt, low, T=1.0, max_tokens 4096, 합친 salvage none·T=1.0, all-one 투표, 답 없으면 "A")은 같다. 샘플 4는 이번 실행일(12/12 저녁)에 받았으므로 샘플 1~3과 실행 시각이 다르다(기존 G4도 같음).

추가로 dev에서는 기존 G4 로그(`../mmlu_baselines/logs/g4_low_t10_dev.jsonl`, 하드링크, 읽기만)에 dev Goe 근거 캐시로 salvage만 새로 호출해, 이전 dev 샘플 기준 G4oe도 낸다(dev Goe 76.6%, dev G4 75.8%와 대응 비교).

## 파일과 실행

- `run.sh`: 전체 실행(`setsid nohup bash run.sh > logs/run.out 2>&1 < /dev/null &`). 단계마다 `--resume` 재시도.
  1. full 샘플 4(`run_gen.py --n 1`, workers 14, 백그라운드) → `logs/full/g4_extra1.jsonl`
  2. 그동안 dev G4oe salvage → `logs/dev/g4.salvage_all_ev.jsonl`
  3. `merge.py`로 샘플 1~3 + 4 → `logs/full/g4.jsonl`
  4. salvage G4oe(`g4.salvage_all_ev.jsonl`), G4(`g4.salvage_all.jsonl`)
  5. `report.py` → `logs/report.out`, `results/full/`(G4·G4oe 제출 형식 CSV, `per_question.csv`)
- 코드는 `../mmlu_rag2/`(run_gen, salvage), `../mmlu_full_eval/`(with_input, check)를 수정 없이 사용.
- 커밋하지 않는 파일(`.gitignore`): `logs/full/g4_extra1.jsonl`은 `.gz`로만 커밋(22MB → gzip). `logs/full/g4.jsonl`은 `gunzip -k logs/full/g4_extra1.jsonl.gz` 뒤 `python merge.py ../mmlu_full_eval/logs/full/g.jsonl logs/full/g4_extra1.jsonl logs/full/g4.jsonl`로 다시 만든다(`g.jsonl`도 `g.jsonl.gz`에서 풀어야 함). `logs/dev/g4.jsonl`은 기존 G4 로그의 하드링크, `*.option_hits.jsonl`은 Goe 검색 캐시 복사본이다.

## 결과 (12/12 17:21–18:39, 1회, 객관적 수치)

전체 출력: `logs/report.out`, 단계 로그 `logs/run.out`. 실행 커밋 `69ecffbe` + 이 폴더(실행 시 커밋 전).

실행
- 새 호출: 샘플 4 reasoning 1,990(오류 0, API 재시도가 있었던 요청 35개), salvage G4oe 1,168, G4 1,168, dev G4oe 307.
- G4 salvage 2문항(mmlupro-10845, mmlupro-1014)은 429로 6회 시도 후 실패했고, 재시도 단계에서 그 2문항만 다시 호출해 응답을 받음. 나머지 salvage 오류 0.
- 잘린 샘플 3,603/7,960(45%), 4개 모두 잘린 문항 621(3샘플 기준 672). salvage 필요·응답 1,168/1,168. 파싱 실패 salvage G4 0, G4oe 1. 답 없음 → "A": G4 0, G4oe 1.
- 호출 평균 4.59·최대 5(front 없음).

정확도 (1,977 / dev 500 / test 1,477 / 샘플 13 | 1,977 분야별 business/history/law/philosophy/psychology)

| 시스템 | 1,977 | dev | test | 샘플 13 | 분야별 |
|---|---:|---:|---:|---:|---|
| G | 74.7 | 73.6 | 75.0 | 69.2 | 86.5/69.8/63.5/72.5/80.8 |
| Goe | 75.0 | 74.4 | 75.2 | 61.5 | 87.0/69.0/65.0/73.2/80.2 |
| E | 74.9 | 74.0 | 75.2 | 69.2 | 87.5/70.3/63.5/72.5/80.2 |
| G-min | 74.8 | 73.6 | 75.2 | 61.5 | 87.8/69.0/63.2/74.0/79.8 |
| **G4** | 75.6 | 74.6 | 76.0 | 69.2 | 87.2/69.5/65.8/74.5/80.8 |
| **G4oe** | 75.3 | 74.8 | 75.4 | 76.9 | 87.5/69.5/65.0/73.8/80.2 |

대응 비교 (a → b, b − a, paired bootstrap 95% CI, exact McNemar)

| 비교 | 1,977 | test 1,477 | dev 500 |
|---|---|---|---|
| Goe → G4oe (4번째 샘플) | +0.3%p [−0.6, +1.3] p=0.60 | +0.3 [−0.9, +1.4] p=0.73 | +0.4 [−1.2, +2.0] p=0.80 |
| G4 → G4oe (근거) | −0.4%p [−1.2, +0.5] p=0.46 | −0.5 [−1.5, +0.4] p=0.33 | +0.2 [−1.2, +1.8] p=1.00 |
| G → G4 | +1.0%p [+0.1, +1.9] p=0.059 | +0.9 [−0.2, +2.1] p=0.13 | +1.0 [−0.6, +2.8] p=0.36 |
| G → G4oe | +0.6%p [−0.3, +1.5] p=0.24 | +0.4 [−0.7, +1.4] p=0.53 | +1.2 [−0.6, +3.0] p=0.29 |
| E → G4oe | +0.4%p p=0.48 | +0.3 p=0.73 | +0.8 p=0.52 |
| G-min → G4oe | +0.5%p p=0.39 | +0.2 p=0.81 | +1.2 p=0.26 |
| B0 → G4oe | +9.8%p [+8.0, +11.5] p<0.001 | +9.4 p<0.001 | +10.8 p<0.001 |
| B1-TW → G4oe | +11.2%p p<0.001 | +11.0 p<0.001 | +12.0 p<0.001 |
| B0 → G4 | +10.1%p p<0.001 | +10.0 p<0.001 | +10.6 p<0.001 |

이전 dev 샘플 기준 (12/05 G 샘플 1~3 + 기존 G4 샘플 4): G4oe 76.2%. G4 75.8% 대비 +0.4%p p=0.80, Goe 76.6% 대비 −0.4%p p=0.83, G 74.6% 대비 +1.6%p p=0.17, G 재실행 76.0% 대비 +0.2%p p=1.00. 잘린 샘플 926/2,000, salvage 307/307, 오류 0.

해석 (판단)
- G4oe는 Goe·G4·G·E·G-min 어느 것과도 유의한 차이가 없다. 4번째 샘플의 효과(Goe → G4oe)와 근거의 효과(G4 → G4oe) 모두 CI가 0을 포함한다.
- G → G4(+1.0%p, p=0.059)는 1,977에서 bootstrap CI가 0을 겨우 넘지만 McNemar로는 유의하지 않고 test만 보면 CI가 0을 포함한다. "4번째 샘플이 도움이 된다"고 확정할 근거는 아니다.
- 샘플 13문항의 차이(G4oe 10/13)는 문항 1~2개 차이라 비교 근거가 되지 않는다.
