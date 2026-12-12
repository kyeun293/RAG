# MMLU-Pro 파트 정리 (wiseji) — 팀원·에이전트용

작성 2026-12-12. 기준 커밋 `4e36e042`(브랜치 `wiseji`, 12/12 19:10). 이 문서는 wiseji의 MMLU-Pro 작업(12/03~12/12)을 한곳에 모은 안내서다.
수치는 아래 "근거" 열의 파일에서 나왔다. 확인할 때는 이 문서보다 근거 파일을 우선한다.

## 에이전트가 읽을 때

- 모든 경로는 저장소 루트 기준이다(`base_taein/...`). 각 폴더의 `README.md`가 그 실험의 원본 기록이다.
- 이 문서에서 "객관적 결과"와 "판단"은 분리해 두었다. 판단(8절)은 미검증이다. 결론을 낼 때는 숫자와 p값을 근거 파일에서 다시 확인한다.
- 정확도는 따로 적지 않으면 dev 500문항(`base_taein/mmlu_improved/splits/split.csv`의 split=dev) 기준이다.
- p는 같은 문항 쌍에 대한 exact McNemar 검정이다. "+a/−b"는 비교하는 두 실행 중 한쪽만 맞힌 문항 수다.
- 다음은 이 저장소에 없다. 경로가 보이지 않으면 아래 이유 때문이다.
  - 인덱스(`*/index/`), 큰 로그 일부, `.env`는 gitignore다.
  - 다시 만드는 큰 로그: `mmlu_baselines/logs/g4_low_t10_dev.jsonl`(21MB, 커밋 안 함, `merge_g4.py`), `mmlu_g4oe/logs/full/g4.jsonl`(`.gz`를 푼 뒤 `merge.py`, 방법은 그 README).
  - `/home/airlab/...` 경로는 wiseji 로컬 머신(airlab)의 경로다.
- API Key는 어디에도 기록하지 않는다. 실행 스크립트는 `.env`의 `UPSTAGE_API_KEY`를 환경변수로 읽는다.

## 0. 요약

- **기준선:** 1,977문항에서 B0(검색 없음) 65.5%, B1(단순 RAG) 62.0~64.0%다. B1-T·W는 B0보다 유의하게 낮았고, B1-TW는 −1.5%p(p=0.16)였다.
- **G:** reasoning low 3회, 잘린 추론에서 답을 받는 salvage 1회, 다수결을 합친 구성이다.
  - dev 74.6~76.0%, 1,977문항 74.7%다. B0 대비 +9.2%p(p<0.001)다.
  - 이 향상은 생성 쪽에서 나왔고 검색 효과가 아니다.
- **검색 근거 투입:** B1, HyDE, 선택지별 검색, BookRAG, CRAG식 필터, 압축, verifier 등을 시도했다. 대응하는 검색 없는 실행보다 유의하게 높은 구성은 없었다.
  - 유의하게 낮은 구성: BookRAG v1·v2+G, HyDE+G, HyDE-G2, A3 등.
  - 차이를 검출하지 못한 구성: Goe, E, G4oe, Comp, CRAGk, cbq의 HQ 등.
- **전체 평가 (12/12, 1,977 + 공식 샘플 MMLU 13):** 여섯 구성을 같은 reasoning 샘플 위에서 비교했다.
  - G 74.7, G-min 74.8, Goe 75.0, E 74.9, G4 75.6, G4oe 75.3%. B0 대비 +9.2~+10.1%p(모두 p<0.001)다.
  - G→G4 +1.0%p(95% CI +0.1~+1.9, p=0.059). 계산한 나머지 시스템 간 비교는 모두 ≤0.6%p, p≥0.24다.
  - 근거 효과 G4→G4oe −0.4%p(p=0.46), 4번째 샘플 효과 Goe→G4oe +0.3%p(p=0.60).
  - test 1,477에서도 B0 대비 +9.0~+10.0%p다. test는 이 전체 평가에서 처음 썼다(8절).
- **cbq (12/12, dev):** closed-book 답과 query를 먼저 쓰고 hybrid 검색으로 다수결하는 구조다.
  - HQ 66.4% 대 같은 구조에서 검색만 뺀 CB 67.2%(−0.8%p, p=0.71). query 추가, BM25 추가의 효과도 모두 p≥0.21이다.
  - reasoning none 기반이라 G와 생성 방식이 다르다. G 대비 −8.2%p(p<0.001).
- **상태:** 최종 MMLU 시스템은 정하지 않았다. 제출 형식으로 돌릴 단일 `run.py`는 없다(7절). 학칙 문항은 범위 밖이다.

## 1. 작업 흐름

| 날짜 | 폴더 | 확인하려던 것 | 결과 | 근거 |
|---|---|---|---|---|
| ~12/03 | (저장소 밖: 코퍼스) | 교재 KB 원본 | 추가 21종 수집·권리 검토·업로드, OpenStax 24종 업로드·라이선스 확인 | Drive README |
| 12/03~04 | `mmlu_b1` | KB만 바꾼 단순 RAG | T 62.0, W 63.3, TW 64.0% 대 B0 65.5%. B0 재실행 시 문항의 12%가 정오 변경 | `mmlu_b1/README.md` 결과 |
| 12/04 | `mmlu_improved` | 분할, 다수결, context 조건 | B0 다수결 67.2%. 검색 변형 중 B0 다수결보다 유의하게 높은 것 없음(최고 67.4%, +0.2%p, p=1.00) | `mmlu_improved/README.md` |
| 12/04~05 | `mmlu_rag2` | reasoning_effort, 잘림, 근거 위치 | reasoning만 켜고 투표하면 B0 다수결보다 낮음(잘린 샘플은 답이 없음). salvage를 붙인 G 74.6~76.2%. 근거 투입은 대응 실행보다 유의하게 높은 것 없음 | `mmlu_rag2/README.md` 1, 3절 |
| 12/05~06 | `mmlu_bookrag` | 트리·엔티티 구조 검색 | v1+G 70.2, v2+G 70.8%로 G보다 유의하게 낮음 | `mmlu_bookrag/README.md` 1절 |
| 12/06 | `mmlu_bookrag_plus` | HyDE, CRAG식 필터, 압축 | 69.8~73.2%. 모두 대응 G·G2보다 수치상 낮음(유의한 것: HyDE, HyDE-G2) | `mmlu_bookrag_plus/README.md` 3절 |
| 12/08~11 | `mmlu_bookrag_c4` | front 1 + agent 4 설계 | front v5 고정. A1~A4, E, V0~V3, effort 섞기, T07/SHUF/BUDGET, FG/FGOE 모두 G보다 유의하게 높지 않음 | `mmlu_bookrag_c4/README.md` |
| 12/12 | `mmlu_full_eval` | 후보 4개(G, G-min, Goe, E)를 1,977 + 공식 샘플 13에서 | 74.7~75.0%, 시스템 간 p≥0.55 | `mmlu_full_eval/README.md` Results |
| 12/12 | `mmlu_baselines` | 검색 없이 투표만 했을 때, reasoning 4회(dev) | B0 다수결 N=1~5: 63.4~67.8%. G4 75.8%(G 대비 p=0.35) | `mmlu_baselines/README.md` 1, 3절 |
| 12/12 | `mmlu_cbq` | closed-book 답 + query → dense+BM25 RRF → 다수결, 부분별 대조 4개 | HQ 66.4% 대 CB 67.2%(p=0.71). 부분별 비교 모두 p≥0.21 | `mmlu_cbq/README.md` 2절 |
| 12/12 | `mmlu_g4oe` | G4와 G4oe를 전체 평가와 같은 샘플로 1,977 + 13에서 | G4 75.6, G4oe 75.3%. G→G4 p=0.059, 그 밖의 비교 p≥0.24 | `mmlu_g4oe/README.md` 결과 |

## 2. 용어

작업 중에 붙인 이름과, 일반 용어라도 이 프로젝트에서 뜻이 좁혀진 것만 적었다.

### 기준선과 데이터
- **B0**: 검색 없이 1회 답한다(T=0, reasoning none). yeeun `openstax_BookRAG/run.py --mode llm`의 결과다. system prompt는 `LLM_ONLY_SYSTEM`(`base_taein/mmlu_b1/config.py`에 원문 사본이 있음).
- **B1 (-T/-W/-TW)**: 단순 RAG다. 500자 청크(overlap 100)를 문제 전체로 dense top-5 검색하고 1회 답한다. B0 prompt에 passage 문장 하나와 context만 더한다. T는 교재 45종, W는 Wikipedia full, TW는 둘 다다.
- **dev / test**: 위 분할이다. dev에서 두 실행의 차이를 볼 때 95% CI 반폭은 약 ±3~4%p다.

### 생성 쪽
- **다수결**: self-consistency다. 같은 messages로 여러 번(T=1.0) 답하게 하고 다수결한다. 파싱 실패 샘플은 빼고, 동점이면 먼저 나온 답, 표가 없으면 "A"다(`mmlu_improved/run_vote.py`).
- **reasoning_effort**: solar-mini4의 추론 강도 옵션이다. 추론 토큰도 `max_tokens` 4096에 포함된다.
- **잘림**: `finish_reason=length`로 답 없이 끝난 샘플이다. low에서 샘플의 약 45~46%가 잘렸고, law·philosophy에 몰려 있다.
- **salvage**: 잘린 추론을 붙여 답만 고르게 하는 추가 호출이다(reasoning none, T=1.0, `mmlu_rag2/salvage.py`).
  - 샘플별 salvage: 잘린 샘플마다 1회.
  - 합친 salvage(`--combined`): 잘린 샘플이 있는 문항만, 문항당 1회.
- **all-one 투표**: 끝난 샘플의 답과 합친 salvage의 답(1표)으로 다수결한다(`mmlu_rag2/analyze.py` docstring).

### G 계열 시스템
- **G**: reasoning low 3회(B0 prompt, T=1.0)와 합친 salvage(all-one)다. 검색 없이 최대 4회 호출한다.
  - dev 로그: `mmlu_rag2/logs/g_re-low_vote_t10_dev.jsonl`. "G 재실행"(76.0%)은 같은 reasoning 샘플에서 salvage만 다시 돌린 것이다.
  - 전체 평가의 G는 reasoning 샘플을 새로 받은 별도 실행이다(`mmlu_full_eval/logs/full/g.jsonl.gz`).
  - PROJECT 문서의 **G\***는 "검색 없는 최선의 생성 구성"을 가리키는 자리표시 이름이다.
- **G2**: reasoning 2회와 salvage다. CRAG 계열과 호출 수를 맞추려고 만들었다.
- **G-min**: G에서 salvage 호출만 reasoning minimal로 바꾼 것이다.
- **Goe**: G의 salvage 호출에 B1 선택지별 근거를 넣은 것이다. query는 "stem + 선택지 하나"이고 선택지마다 top-2를 쓴다(`salvage.py --option-evidence`). reasoning 호출에는 근거가 없다.
- **E**: Goe와 같은 방식인데 근거를 BookRAG-TW v2 검색으로 가져오고 front v5 plan의 concepts를 쓴다(`mmlu_bookrag_c4/option_retrieve.py --variant a`).
- **G4 / G4oe**: G·Goe에 같은 설정의 reasoning 샘플 1개를 더한 것이다(low 4회 + 합친 salvage, 최대 5회, front 없음).
  - 앞의 샘플 3개는 비교 대상 G와 공유한다. dev 실행(`mmlu_baselines`)은 12/05 dev G 샘플, 전체 실행(`mmlu_g4oe`)은 전체 평가 G 샘플이다.
  - 4번째 샘플은 12/12에 받았으므로 앞의 3개와 실행 시각이 다르다.

### 분석용 판정
- **D1 판정**: 분석 전용이다. 정답을 아는 LLM이 passage를 2(결정적)/1(주제만)/0(무관)으로 매기고, 2가 있는 문항의 비율을 센다(`mmlu_rag2/evidence.py`).
  - 후한 판정이라 상한으로 읽는다.
  - 다시 판정하면 약 7%p 움직인다.
- **blind 판정·라우팅**: 정답을 모르는 같은 판정이다(`evidence.py --blind`). 정답 기준 판정 대비 precision 68%, recall 86%다. 판정 결과로 context를 넣을지 고르는 것이 라우팅이다.
- **170문항**: dev에서 G의 3샘플이 모두 잘린 문항이다. G의 잘림 기준으로 골랐으므로 다른 실행과 비교할 때 대칭이 아니다.
- **dev150**: D1 판정용 고정 표본이다(분야당 30문항).

### BookRAG 계열
- **Formulator**: BookRAG 질의 분석 호출이다. domain, concepts, queries를 JSON으로 내고 답은 하지 않는다.
- **front / agent**: c4 구조다. 문항당 5회 = 고정 front 1회(domain 분류 + query 재작성) + agent 4회(설계 대상)다. front는 최종 시스템에서 팀원 구현으로 바꿀 임시 구성이다.
- **front v5**: 확정한 front prompt와 하위 분야 매핑이다(`mmlu_bookrag_c4/front.py`). 매핑은 "logic"→philosophy처럼 분야 밖 단어를 바꿔 준다. prompt와 매핑 모두 dev 500에 맞췄다.
- **breadcrumb**: "문서 제목 > 장 > 절" 경로다. BookRAG 청크 앞에 붙여 임베딩했다.
- **skyline**: (구조 점수, 텍스트 점수)에서 다른 청크에 지배되지 않는 청크를 먼저 고르는 BookRAG 랭킹이다.
- **v1 / v2**: BookRAG 검색의 두 버전이다.
  - v1: context 6청크·7,000자.
  - v2: 구조 점수에서 청크 자신의 점수를 빼고, 선택지의 한 단어 엔티티를 빼고, context를 3청크·3,000자로 줄였다.
- **Comp / Comp-noHyDE / Comp800**: LLM 없이 하는 문장 단위 압축이다. 질문(과 HyDE 글)과의 임베딩 유사도 순으로 1,500자(Comp800은 800자)까지 남긴다. Comp-noHyDE는 질문만으로 고른다.
- **CRAG / CRAGk**: CRAG식 필터다. LLM 1회로 후보 6청크를 2/1/0으로 판정하고, 2인 청크의 결정 문장만 넣는다. 2가 없으면 context 없이 답한다. CRAGk는 키 형식 출력으로 파싱 실패를 없앤 버전이다.

### c4 후보 이름
- **A1~A4**: front v5 plan으로 기존 기법을 다시 돌린 후보다. A1은 v2, A2는 Comp-noHyDE, A3는 CRAG, A4는 CRAGk다.
- **V0~V3 / R1~R3**: 4번째 호출을 verifier로 쓴 실행이다. V0는 근거 없음, V1은 근거 있음, V2는 minimal, V3는 중립 재판단 prompt다. R1~R3는 verifier 답을 반영하는 규칙이다.
- **M1·M2·S1·S2·D1·D2**: low와 minimal 샘플을 섞는 규칙이다(c4 README 3.4). 여기의 D1은 D1 판정과 다른 것이다.
- **T07 / SHUF / SHUF2 / BUDGET**: 각각 reasoning T=0.7, 샘플 2·3 선택지 섞기, SHUF의 salvage 형식 변경, 길이 제한 문장 추가다.
- **FG / FGOE**: FG는 front의 domain·concepts를 agent prompt에 넣은 G다. FGOE는 FG에 front domain 문서로 제한한 선택지별 근거를 더한 것이다.

### cbq
- **Call 1**: B0 prompt 앞에 query 지시를 넣은 호출이다. query 2~3개를 먼저 쓰고 짧게 풀어 답한다(reasoning none).
- **HQ / CB / H0 / DQ / D0 (조건)**: 모두 Call 1 출력을 공유하고 Call 2~5(B1 prompt, T=1.0)를 새로 실행한다.
  - HQ: hybrid(dense + BM25, RRF), 문제 + query로 검색. 제안 구조.
  - CB: 검색 없음(B0 prompt).
  - H0: hybrid, 문제만으로 검색.
  - DQ: dense만, 문제 + query로 검색.
  - D0: dense만, 문제만으로 검색(B1 검색과 같음).
- **P4+ / P4 / P5 / R3 / R4 (투표 정책)**: 사전 지정 주 정책은 P4+다. Call 1~4로 4표를 투표하고, 동률이거나 파싱 실패가 있으면 Call 5를 더한다. P4는 항상 4표, P5는 항상 5표, R3·R4는 Call 1을 뺀 3·4표다.
- **RRF**: 여러 순위 목록(검색 문자열 × dense/BM25)을 순위 역수(k=60)로 합치는 방법이다.

## 3. 시스템별 결과

호출은 문항당 최대 LLM 호출 수다(임베딩 제외). "낮음"은 p<0.05일 때만 붙였다.

| 시스템 | 폴더 | 구성 | 호출 | 정확도 | 비교 |
|---|---|---|---|---|---|
| B0 | yeeun | 검색 없음, T=0 | 1 | 1,977: 65.5% (dev 64.0) | – |
| B1-T / W / TW | mmlu_b1 | dense top-5 | 1 | 1,977: 62.0 / 63.3 / 64.0% | B0 대비 −3.5 (p<0.001) / −2.2 (p=0.034) / −1.5 (p=0.16) |
| B0 다수결 | mmlu_improved, mmlu_baselines | T=1.0 | 3 (N=5는 5) | N=3 67.2, N=5 67.8% | B0 1회 대비 +3.2 (p=0.048) / +3.8 (p=0.014) |
| B1-TW 다수결 | mmlu_improved | T=1.0, 3회 | 3 | 63.8% | B0 다수결 대비 −3.4 (p=0.09) |
| 1차 변형 4종 | mmlu_improved | 유사도 게이트, 불확실할 때만 context, stem query, context 혼합 | ≤5 | 63.2~67.4% | B0 다수결보다 유의하게 높은 것 없음(최고 67.4%, p=1.00) |
| reasoning만 | mmlu_rag2 | effort minimal~high, 투표만 | 3 | 61.0~64.2% | B0 다수결 대비 low~high 낮음 (p≤0.025) |
| **G** | mmlu_rag2 | low 3 + 합친 salvage | 4 | 74.6 / 재실행 76.0%; 1,977: 74.7% | B0 다수결 대비 높음 (p<0.001) |
| G-min | mmlu_rag2 | salvage만 minimal | 4 | 76.2%; 1,977: 74.8% | 1,977에서 G 대비 p=0.81 |
| **G4** | mmlu_baselines, mmlu_g4oe | low 4 + 합친 salvage | 5 | 75.8%; 1,977: 75.6% | dev G 대비 +1.2 (p=0.35); 1,977에서 G 대비 +1.0 (p=0.059) |
| G + B1-TW (reasoning 호출에) | mmlu_rag2 | medium | 4~5 | 72.0 / 71.8% | 검색 없는 같은 실행 72.8% 대비 p=0.68 / 0.58 |
| **Goe** | mmlu_rag2 | salvage에 B1 선택지별 근거 | 4 | 76.6%; 1,977: 75.0% | G 재실행 대비 p=0.66; 1,977에서 G 대비 +0.3 (p=0.55) |
| **G4oe** | mmlu_g4oe | low 4 + Goe의 salvage | 5 | 76.2%; 1,977: 75.3% | 1,977에서 G4 대비 −0.4 (p=0.46), Goe 대비 +0.3 (p=0.60) |
| HyDE 근거 | mmlu_rag2 | salvage 또는 reasoning 호출에 | 5 | 75.0 / 73.4% | reasoning 투입: G 계열 대비 p=0.08~0.50 |
| 5번째 재판단 | mmlu_rag2 | 약한 표에서 근거 유무로 | 5 | 69.0 / 69.2% | G보다 낮음(+13/−41, +12/−39). 근거 유무 간 검정 없음 |
| blind 라우팅 | mmlu_rag2 | 판정 후 context 선택 | 5~6 | 71.6~75.2% | 검색 없는 대응 실행(72.8 / 74.6~76.2%)과 비슷한 범위, 검정 없음 |
| BookRAG none 다수결 v1 | mmlu_bookrag | Formulator + none 3회 | 4 | T 61.2, TW 60.6% | B0 다수결 대비 낮음 (p=0.002 / 0.001) |
| BookRAG-TW v1 / v2 + G | mmlu_bookrag | Formulator + G | 5 | 70.2 / 70.8% | G 대비 낮음 (p=0.015 / 0.029) |
| HyDE / Comp / Comp-noHyDE / Comp800 + G | mmlu_bookrag_plus | BookRAG v2 + 기법 | 5 | 70.0 / 72.6 / 73.2 / 71.2% | G 대비 p=0.010 (낮음) / 0.26 / 0.48 / 0.060 |
| HyDE-G2 / CRAG / CRAGk | mmlu_bookrag_plus | reasoning 2회 | 5 | 69.8 / 70.6 / 71.6% | G2 73.8% 대비 p=0.033 (낮음) / 0.064 / 0.23 |
| A1 / A2 | mmlu_bookrag_c4 | front v5 + v2 / Comp-noHyDE + G | 5 | 71.4 / 73.0% | G 대비 p=0.068 / 0.39; A1은 G 재실행 대비 p=0.004 (낮음) |
| A3 / A4 | mmlu_bookrag_c4 | front v5 + CRAG / CRAGk + G2 | 5 | 68.8 / 71.2% | G2 대비 p=0.002 (낮음) / 0.15 |
| **E** | mmlu_bookrag_c4 | front v5 + salvage에 BookRAG 선택지별 근거 | 5 | 75.6%; 1,977: 74.9% | G 대비 p=0.30; 1,977에서 +0.2 (p=0.71) |
| V0~V3 | mmlu_bookrag_c4 | verifier | 5 | 73.8~75.2% | G·G 재실행보다 높은 것 없음. V3는 G-min·Goe보다 낮음 |
| effort 섞기 6종 | mmlu_bookrag_c4 | low와 minimal 섞기 | 5 | 68.2~72.8% | 5종은 G 대비 낮음 (p≤0.002). D1은 −1.8%p, p=0.15 |
| T07 / BUDGET / SHUF / SHUF2 | mmlu_bookrag_c4 | reasoning 새로 실행 | 5 | 74.2 / 74.0 / 67.8 / 66.2% | p≥0.15 / SHUF 둘은 p<0.001 (낮음) |
| FG / FGOE | mmlu_bookrag_c4 | front 출력을 agent prompt에 | 5 | 73.8 / 73.4% | G 대비 p=0.68 / 0.46; FGOE는 Goe 대비 p=0.029 (낮음) |
| cbq HQ / CB / H0 / DQ / D0 | mmlu_cbq | Call 1 + 검색 + Call 2~5, 정책 P4+ | 5 (평균 4.1) | 66.4 / 67.2 / 64.4 / 67.0 / 65.2% | 주 비교 CB→HQ −0.8 (p=0.71). G 대비 HQ −8.2 (p<0.001) |

dev 수치는 이전 dev 실행(12/05 G 샘플 기준)이고, 1,977 수치는 아래 전체 평가다. 같은 시스템이라도 두 실행의 dev 수치가 다르다(8절).

### 전체 평가 (1,977 + 공식 샘플 13)

여섯 구성은 reasoning 샘플 1~3을 공유하고, G4·G4oe만 샘플 4를 더 쓴다. 시스템 간에 다른 것은 샘플 4와 salvage 호출이다.

| 시스템 | 1,977 | dev 500 | test 1,477 | 샘플 13 | 분야별 1,977 (business / history / law / philosophy / psychology) |
|---|---:|---:|---:|---:|---|
| G | 74.7 | 73.6 | 75.0 | 69.2 | 86.5 / 69.8 / 63.5 / 72.5 / 80.8 |
| G-min | 74.8 | 73.6 | 75.2 | 61.5 | 87.8 / 69.0 / 63.2 / 74.0 / 79.8 |
| Goe | 75.0 | 74.4 | 75.2 | 61.5 | 87.0 / 69.0 / 65.0 / 73.2 / 80.2 |
| E | 74.9 | 74.0 | 75.2 | 69.2 | 87.5 / 70.3 / 63.5 / 72.5 / 80.2 |
| G4 | 75.6 | 74.6 | 76.0 | 69.2 | 87.2 / 69.5 / 65.8 / 74.5 / 80.8 |
| G4oe | 75.3 | 74.8 | 75.4 | 76.9 | 87.5 / 69.5 / 65.0 / 73.8 / 80.2 |

| 대응 비교 (a → b) | 1,977 | test 1,477 |
|---|---|---|
| G → Goe / E | +0.3 [−0.5, +1.1] p=0.55 / +0.2 [−0.6, +1.0] p=0.71 | p≥0.79 |
| G → G4 (4번째 샘플, 근거 없음) | +1.0 [+0.1, +1.9] p=0.059 | +0.9 [−0.2, +2.1] p=0.13 |
| Goe → G4oe (4번째 샘플, 근거 있음) | +0.3 [−0.6, +1.3] p=0.60 | +0.3 [−0.9, +1.4] p=0.73 |
| G4 → G4oe (근거) | −0.4 [−1.2, +0.5] p=0.46 | −0.5 [−1.5, +0.4] p=0.33 |
| B0 → G·G-min·Goe·E / G4 / G4oe | +9.2~+9.5 / +10.1 / +9.8, 모두 p<0.001 | +9.0~+10.0, 모두 p<0.001 |

- [ ] 안은 paired bootstrap 95% CI다. G4와 Goe·E·G-min 사이처럼 표에 없는 쌍은 계산하지 않았다.
- 샘플 13문항의 차이는 문항 1~2개 차이다.
- 실행: 오류 0(429는 재시도로 해결). 잘린 샘플은 3샘플 기준 2,684/5,970, 4샘플 기준 3,603/7,960이다. 호출 평균은 G 계열 3.56(+front 1은 E만), G4 계열 4.59다.
- 근거: `mmlu_full_eval/logs/full/report.out`, `mmlu_g4oe/logs/report.out`.

## 4. 기법별 결과

| 기법 | 적용한 곳 | 결과 |
|---|---|---|
| Dense 검색 top-k | B1, 대부분 | B1은 B0보다 수치상 낮음(TW는 p=0.16). k>5는 D1만 측정(정확도 실행 없음) |
| KB 선택 T/W/TW | B1, BookRAG | B1에서 TW > T (+2.0%p, p=0.039). BookRAG T와 TW는 p=0.84 |
| Self-consistency | 1차, 기준선, G, G4 | B0에서 N=3 +3.2%p (p=0.048). N=3/4/5 간 차이는 유의하지 않음. reasoning 3→4회는 G→G4 dev +1.2%p (p=0.35), 1,977 +1.0%p (p=0.059), Goe→G4oe 1,977 +0.3%p (p=0.60) |
| Temperature | 1차, T07 | 1.0으로 고정(T1.0−T0 p=0.09). T07은 G와 유의한 차이 없음 (p=0.87) |
| Reasoning effort | 2차, c4 | effort만 켜면 잘림으로 낮아짐. 섞기는 G보다 낮음 |
| **Salvage** | 2차 이후 | reasoning low와 함께 쓴 G가 B0 다수결 대비 +7.4~8.8%p (p<0.001). salvage 없이 같은 low 샘플로 투표하면 62.6%. salvage 재실행만으로 약 1.5%p 변동 |
| 근거를 넣는 위치 | 2차, BookRAG, c4 | reasoning / salvage / 5번째 호출 어느 쪽도 대응 실행보다 유의하게 높지 않음 |
| 선택지별 검색 | Goe, E, FGOE, G4oe | dev 수치상 최고(76.6 / 75.6%). 1,977에서는 G 대비 +0.2~0.3%p (p≥0.55), G4 대비 G4oe −0.4%p (p=0.46) |
| Query 변형 | 1차, 2차 | stem query는 검색이 절반 바뀌었지만 정확도 차이 −0.6%p (p=0.83) |
| HyDE | 2차, plus | D1은 단일 query 중 최고. 정확도 향상 없음. BookRAG에 붙이면 낮음 (p=0.010) |
| 유사도·불확실성 게이트 | 1차 | B0 다수결보다 유의하게 높은 것 없음 (최고 +0.2%p, p=1.00) |
| LLM 판정 → 라우팅 | 2차 | 검색 없는 대응 실행과 비슷한 범위, 검정 없음 |
| CRAG식 필터 | plus, A3·A4 | 모두 G2보다 수치상 낮음(A3 p=0.002, CRAGk p=0.23). 목록 형식 출력은 약 11% 파싱 실패, 키 형식은 0 |
| 문장 압축 | plus, A2 | G 대비 p=0.39~0.48 |
| 구조 청킹 + breadcrumb | BookRAG | 이 기법만 분리한 실험 없음 |
| Dense + BM25 | BookRAG(가중합), cbq(RRF) | cbq에서 BM25를 더한 비교: DQ→HQ −0.6%p (p=0.81), D0→H0 −0.8%p (p=0.73) |
| 엔티티 그래프 + skyline | BookRAG | v2에서 작동하게 해도 v1과 +0.6%p (p=0.78) |
| closed-book 답을 표에 추가 | cbq Call 1 | 같은 조건에서 Call 1 표를 더하면(R3→P4) +0.2~+3.2%p. p<0.05는 DQ뿐 (p=0.020) |
| Query 재작성 / domain 분류 | Formulator, front v5, cbq Call 1 | cbq에서 query를 더한 비교: H0→HQ +2.0%p (p=0.21), D0→DQ +1.8%p (p=0.34). front v5 domain: dev 92.0%(prompt를 맞춘 데이터), test 93.1%. D1은 대조군과 유의한 차이 없음 (43.5 대 45.7%, p=0.86) |
| front 출력을 prompt에 | FG, FGOE | G보다 수치상 낮음 (p=0.68 / 0.46) |
| Verifier | V0~V3 | G·G 재실행보다 유의하게 높은 것 없음(최고 V0 75.2%). 사전 규칙에 따라 4회 후 중단 |
| 선택지 섞기 | SHUF | 유의하게 낮음. 끝난 샘플 정확도는 G와 비슷했고 salvage 정답률이 낮았음 (35 대 58%) |
| KB 축소·추가 | 2차(오프라인 분석만) | 실행하지 않음(보류) |

## 5. 자료와 폴더

### 팀원이 쓸 수 있는 자료

| 자료 | 위치 | 용도 |
|---|---|---|
| 추가 교재 21종 원본·README·manifest | Drive Raw https://drive.google.com/drive/folders/1c0k4LeMUxbU4xSSmn4ApYDD-ZIDUzjYu , README https://drive.google.com/file/d/1VqifRIXezHJJrjIntV_A9MUG13zy01PY/view , manifest https://drive.google.com/file/d/1hi6HDj_I1-AEoRIDiv3ijH7CaPC7NVxH/view | 제출 README의 출처·수집일·링크. L09는 제외. L03/L04/L05/L08은 표지 제외 |
| OpenStax 24종 (12/03 다운로드본) | https://drive.google.com/drive/folders/1_B3Ds_R4b1JzqpdoUN5PKt8_2NprfNUg , README https://drive.google.com/file/d/13zxHJFkMZfSUpb_VioYkKrXja-9wmVzs/view | B1·BookRAG 공통 원본. 라이선스 CC BY-NC-SA 4.0 23종, CC BY 4.0 1종(manifest의 일괄 "CC BY 4.0" 표기는 틀림) |
| BookRAG 전처리 데이터 | https://drive.google.com/drive/folders/1ZfyvGzSg5KnojJ9xvyuox9OkYaltk-M4 (3.5GB, SHA256SUMS) | 형식·불러오기: `base_taein/mmlu_bookrag/README.md` 0절. 엔티티→청크 링크만 있고 엔티티 간 간선은 없음 |
| dev/test 분할 | `base_taein/mmlu_improved/splits/split.csv` | dev 500 / test 1,477, 분야별 층화, seed 20261204 |
| 문항별 정오 (전체 평가 6개) | `base_taein/mmlu_g4oe/results/full/per_question.csv` (G·G-min·Goe·E만은 `mmlu_full_eval/results/full/per_question.csv`) | 대응 검정용. 1,990행, split·category 열 포함 |
| 제출 형식 출력 | `base_taein/mmlu_full_eval/results/full/{G,G-min,Goe,E}_{mmlu1977,samples13}.csv`, `base_taein/mmlu_g4oe/results/full/{G4,G4oe}_{mmlu1977,samples13}.csv` | `question_id,responses`. 12개 모두 응답마다 `[ANSWER]: (X)`가 정확히 하나(12/12 확인) |
| B0·B1 로그 | B0: yeeun 브랜치 `base_taein/openstax_BookRAG/logs/resp_mmlu_pro_full_llm.jsonl`. B1: `base_taein/mmlu_b1/logs/b1_{t,w,tw}.jsonl`(로컬), `base_taein/mmlu_b1/results/b1_*.csv` | 기준선 비교 |
| 대응 검정 도구 | `base_taein/mmlu_b1/compare.py` | jsonl의 `question_id`·`letter`를 읽어 정확도, bootstrap 95% CI, exact McNemar, 분야별 결과를 냄. 사용법은 파일 docstring |

Wiki 원본(yunseo `0e819a2`의 `wiki_bookrag/wiki_kb_full`)은 아직 Drive에 올리지 않았다(제출 필수).

### 폴더

| 폴더 | 먼저 볼 곳 | 핵심 파일 |
|---|---|---|
| `base_taein/mmlu_b1` | README 결과, B0 변동, History 분석 | `run.py`, `b1_retriever.py`, `compare.py` |
| `base_taein/mmlu_improved` | 분할, temperature 결정 | `splits/split.csv`, `run_vote.py` |
| `base_taein/mmlu_rag2` | 1절 요약, 3.2 salvage, 3.4 D1 | `run_gen.py`, `salvage.py`, `analyze.py` |
| `base_taein/mmlu_bookrag` | 0절 데이터 형식, 1.5 진단, 3절 설계 | `bookrag_retriever.py`, `build_*.py`, `run_retrieve.py` |
| `base_taein/mmlu_bookrag_plus` | 3절 | `crag.py`, `compress.py`, `compare_runs.py` |
| `base_taein/mmlu_bookrag_c4` | 1.4, 2, 3.3~3.6절 | `front.py`, `option_retrieve.py`, `verify.py`, `gen3.py`, `front_g.py` |
| `base_taein/mmlu_full_eval` | Results | `run_full.sh`, `report.py`, `with_input.py` |
| `base_taein/mmlu_baselines` | 1절 다수결 N, 2절 분야별, 3절 G4(dev) | `sc_domain.py`, `merge_g4.py`, `analyze_g4.py`, `results/g4_dev.out` |
| `base_taein/mmlu_cbq` | 0절 사전 설계, 2절 결과 | `run_cbq.py`, `build_bm25.py`, `analyze.py`, `results/analyze_dev.out` |
| `base_taein/mmlu_g4oe` | 결과, 기존 G4와 다른 점 | `run.sh`, `merge.py`, `report.py`, `logs/report.out` |

- 모든 폴더는 `wiseji` 브랜치에 커밋되어 있다. 원격 반영 여부는 `git log origin/wiseji`로 확인한다.
- 모든 폴더는 MMLU-Pro 전용이다. 이전 폴더 코드를 수정하지 않고 import한다. 팀원 코드(`base_taein/*.py`, `taein_BookRAG`, `ewha_only_final`)는 수정하지 않았다.

## 6. 실행·재현

### 공통 설정
- 모델은 `solar-mini4-260922`, `max_tokens` 4096이다. 임베딩은 `solar-embedding-2-passage` / `-query`(1,024차원)다.
- API 한도(응답 헤더 실측): 채팅 100 RPM·1,000,000 TPM, 임베딩 100 RPM·300,000 TPM. 동시에 두 실행을 돌리면 429가 날 수 있다. 각 스크립트의 `--resume`은 실패한 문항만 다시 돈다.
- T=0이어도 결과가 결정적이지 않다. 같은 B0를 다시 돌리면 12%의 정오가 바뀐다. 임베딩도 호출마다 조금 달라 동점에 가까운 청크 순위가 바뀐다.

### 전체 평가 실행
```bash
cd base_taein/mmlu_full_eval
python make_input.py   # data/full_ts13.csv (1,977 + 공식 샘플 13), data/full_ts13_qids.txt
setsid nohup bash run_full.sh full > logs/run_full.out 2>&1 < /dev/null &
# G4·G4oe: 위 실행의 샘플 1~3(logs/full/g.jsonl)과 Goe 검색 캐시를 쓴다
cd ../mmlu_g4oe
setsid nohup bash run.sh > logs/run.out 2>&1 < /dev/null &
```
- `run_full.sh`·`run.sh`는 `.env`와 `.venv`의 경로를 airlab 절대경로로 쓴다. 다른 환경에서는 그 줄을 바꿔야 한다.
- `run_full.sh` 단계: front v5 → G reasoning(동시에 선택지별 검색 2종) → salvage 4종 → `report.py`. 1,990문항에 3시간 10분 걸렸다.
- `run.sh` 단계: 샘플 4 reasoning → `merge.py` → salvage G4oe·G4 → `report.py`. 약 1시간 20분 걸렸다.
- 입력 CSV에는 `question_id, category, prompts, answers` 열이 필요하다. category·answers는 채점에만 쓰인다.

### 시스템별로 필요한 것

| 시스템 | 인덱스 (airlab 디스크 실측) | LLM 호출 / 문항 |
|---|---|---|
| G, G-min | 없음 | reasoning 3 + salvage ≤1 (평균 3.56) |
| Goe | B1 인덱스 `mmlu_b1/index/textbooks` 777MB + `wiki` 4.4GB | 위와 같음 + 임베딩 |
| E | BookRAG 인덱스 `mmlu_bookrag/index/textbooks` 406MB + `wiki` 2.6GB (Drive 공유본 있음) | front 1 + 위와 같음 |
| G4 | 없음 | reasoning 4 + salvage ≤1 (평균 4.59) |
| G4oe | Goe와 같음 | G4와 같음 + 임베딩 |

- B1 인덱스 재구축: 교재 약 70분, Wiki 약 6시간 10분(`mmlu_b1/README.md` 실행 순서).
- BookRAG 인덱스 재구축: 교재 약 1시간, Wiki 약 5시간.

## 7. 통합·제출 때 확인할 것

- **제출용 단일 진입점이 없다.**
  - 출력 CSV는 채점까지 하는 `report.py`가 쓴다. 그래서 정답이 없는 입력에서는 현재 파이프라인을 그대로 쓸 수 없다.
  - 명세의 `run.py`로 묶어야 한다. 입력 `prompts`, 출력 `question_id,responses`, 입력 순서 유지, `question_id`가 없으면 `row-0001` 형식이다.
- **출력 형식은 확인했다.** 전체 평가 출력 12개는 응답마다 `[ANSWER]: (X)`가 정확히 하나다. 표가 없는 문항(시스템당 0~2개)은 "A"다. 공식 `eval.py`는 행 순서로 채점한다.
- **호출 수(≤5):**
  - G·G-min·Goe는 최대 4회, E는 front를 더해 5회다.
  - G4·G4oe는 front 없이 이미 5회다. 학칙 유형 판별이나 front에 LLM 호출을 더하면 한도를 넘는다.
  - 공식 샘플 25문항에서는 학칙 12문항만 한글을 포함한다. 호출 없는 판별(문자 기반 등)을 쓸 수 있는지 통합 때 확인해야 한다.
- **학칙 문항은 처리하지 않는다.** front v5는 MMLU 5개 분야만 출력한다. 유형 판별은 통합 단계에서 붙여야 한다.
- **공식 `course/test_samples.csv`의 선택지 줄 문제가 있다.** row-0015, 0016, 0020은 선택지가 U+2028이나 앞 공백으로 구분되어 있다.
  - 줄 단위로 선택지를 나누는 코드는 이 문항들에서 선택지를 0개로 읽는다.
  - `mmlu_full_eval/with_input.py`가 이 두 가지만 정규화한다. 모델에 보내는 prompt는 그대로다.
- **파서:** `[ANSWER]: A`처럼 괄호가 없으면 `base_taein/utils.py`의 `extract_letter`가 파싱하지 못한다.
- **KB와 명세:** G·G-min·G4는 검색을 쓰지 않는다. 어떤 시스템을 개선 RAG로 낼지, 제출 인덱스를 무엇으로 할지는 명세와 함께 팀이 정한다. Wiki 벡터만 약 4GB라서 TA에게 업로드 제한을 확인해야 한다.

## 8. 해석 시 주의 (판단, 미검증 포함)

- **이 BookRAG는 논문 구조를 참고해 단순화한 구현이다.**
  - 엔티티 그래프는 LLM 추출 KG가 아니고 엔티티→청크 링크뿐이다.
  - 비OpenStax 교재 24개 문서에는 링크가 없다(law 교재 청크의 58%).
  - 이 결과를 BookRAG 방법론 전체로 일반화하지 않는다.
- **CRAG는 원 논문과 다르다.** 웹 검색이 없고 판정기도 같은 LLM이다.
- **temperature 1.0은 고정한 값이다.** 차이가 확인된 값은 아니다(p=0.09).
- **B0 대비 +9~10%p는 호출 수가 다른 비교다.** B0는 1회, G는 최대 4회, G4는 최대 5회다. dev에서 B0 1회→B0 다수결5는 +3.8%p(p=0.014), B0 다수결5→G는 +6.8%p(p<0.001)였다. 두 비교는 따로 한 것이라 더해서 몫을 나누는 분해로 읽지 않는다. B0 다수결은 1,977에서 실행하지 않았다.
- **test 1,477은 이미 두 번 봤다.** 12/12 전체 평가(G·G-min·Goe·E)의 test 결과를 본 뒤 G4·G4oe를 같은 test에 실행했다. 이후 test 수치로 시스템을 고르면 dev에서 고른 것과 마찬가지로 낙관적이다. B1 History 분석은 분할 전에 1,977 전체를 보고 했다.
- **G→G4(+1.0%p)는 경계선이다.** 1,977에서 bootstrap CI 하한이 +0.1이지만 McNemar는 p=0.059이고, test만 보면 CI가 0을 포함한다(p=0.13). dev에서도 +1.0~+1.2%p, p≥0.35였다. "4번째 샘플이 도움이 된다"고 확정할 근거는 아니다.
- **dev 비교 구성 수가 많다.** 2차부터 12/11까지 약 70개이고(1차는 별도), 12/12에 cbq(5조건 × 정책 6개 + Call 1 가중치 6개), G4, G4oe(이전 dev 샘플)가 더해졌다. cbq의 가중치 탐색은 dev에서 고른 것이라 낙관적이다.
- **같은 시스템도 실행마다 dev 수치가 다르다.** 전체 평가의 dev 수치는 이전 dev 실행보다 G·G-min·Goe·E 1.0~2.6%p, G4 1.2%p, G4oe 1.4%p 낮았고, dev 순위도 재현되지 않았다.
- **전체 평가의 여섯 구성은 대부분 구분되지 않는다.** "효과 없음"이 아니라 "차이를 검출하지 못함"이다. G·G-min·Goe·E 사이에서 다른 것은 salvage 호출 하나이고, 그 호출이 쓰인 문항은 1,113/1,990(56%)이다.
- **D1 수치는 상한이다.** "근거가 있어도 BookRAG는 틀린다"는 12/06 해석은 철회했다. 부분집합 비교는 유의하지 않았다. 유의한 결과는 500문항 전체에서 BookRAG+G가 G보다 낮은 것과, v1의 salvage 전 정확도가 낮은 것(p=0.022)이다.
- **분야별 수치는 대부분 검정하지 않았다.** 같은 B0 재실행에서도 분야별 3~4%p, p<0.05가 나왔다(psychology +3.7%p, p=0.017).
- **front v5 test 정확도는 12/12에 새로 계산했다.** `mmlu_full_eval/logs/full/front.jsonl`과 gold category로 계산했고 API 호출은 없었다. README에는 아직 없다.
  - test 93.1%, domain 없음 14개.
  - 분야별: business 95.7, history 96.4, law 98.7, philosophy 82.9, psychology 92.0%.

## 9. 남은 일 (마감 2026-12-13 23:59 KST, 발표 12/14)

- **필수:**
  - 최종 MMLU 시스템 결정
  - 제출용 `run.py`로 묶기, 학칙 파트와 통합(유형 판별, 호출 한도 안에서)
  - 제출 형식 최종 확인
  - Wiki 원본 Drive 업로드와 README(커밋, API, 수집일, CC BY-SA)
  - 최종 KB 인덱스 용량 계산과 TA 확인
- **선택:**
  - OpenStax AI 이용 조건 근거 받기(yeeun)
  - Wiki 수집 스크립트 보관(yunseo)
