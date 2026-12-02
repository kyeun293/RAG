# ewha_only_final

이화여대 학칙(`ewha.pdf`) 객관식 문제용 최종 파이프라인이다. 실험 폴더 `taein_BookRAG`의 **v3.1**과 같은 코드에서 다른 버전 분기만 뺐다.

## 실행

```bash
pip install -r ../requirements.txt
# API 키: 환경변수 UPSTAGE_API_KEY 또는 base_taein/.env (git에 올리지 않음)

python index.py        # index/ 생성 (LLM 호출 0회, 임베딩은 내용이 같으면 캐시 사용)
python run.py --input ../data/ewha_test_full.csv --output results/resp_ewha.csv
python run.py --input ../data/test_samples_ewha.csv --output results/resp_testsamples_ewha.csv
```

출력 CSV 형식은 `question_id,responses`이고 답은 `[ANSWER]: (X)` 형태다. 문항별 로그(검색된 조문, 각 단계의 답, LLM 호출 수)는 `logs/<출력 이름>.jsonl`에 남는다.

## 구성

| 파일 | 역할 |
|---|---|
| `tables.py` | PDF 표 22쪽을 글자 좌표와 표 선으로 다시 만들어 원래 위치에 넣음 (LLM·API 0회) |
| `tree.py` | 문서 트리 생성 (본칙 > 장 > 조, 부칙, 별표) + 구조 edge (조문 상호 참조, 조문 ↔ 개정 부칙) |
| `index.py` | `index/tree.json`(노드 253개, edge 319개)과 `index/node_vecs.npz`(Solar passage 임베딩) 생성 |
| `retrieve.py` | 질의 처리 전체 (아래) |
| `run.py` | CSV 입출력, 병렬 실행, 로그, 정확도 출력 |
| `llm.py` | Solar 호출, 문항당 호출 수 제한(`CallBudget`), 임베딩 |
| `utils.py` | 보기 문자 파싱, 답 추출 |

## 질의 처리 (문항당 LLM 3~5회)

1. **Formulator** (LLM 1회): 질문 유형, 핵심 개념, 하위 질문, 근거 위치(본칙/부칙/별표), 학칙 용어로 바꾼 검색 질의, 가상 조문(HyDE)을 JSON으로 만든다.
2. **검색** (LLM 0회): BookRAG의 트리 인덱스와 연산자 구조를 따르되, 엔티티 그래프와 PageRank는 쓰지 않는다. 그래프를 만들 때 오프라인 LLM 호출이 필요하기 때문이다.
   - 규칙 필터: "제N조"는 해당 조문을, 질문 속 날짜는 그 날짜의 부칙을, 별표 언급은 해당 별표를 넣는다. "정원 외", "정원의 결원"처럼 조건으로 쓰인 "정원"은 별표를 부르지 않고, 학년도가 없으면 현행 별표 1만 넣는다.
   - 텍스트 점수: `0.7 × dense(Solar 임베딩, 보기별 질의) + 0.3 × 문자 bigram BM25`
   - 구조 점수와 Skyline 랭킹, 최소 4개 / 최대 12개 노드, 14,000자 이내, 문서 순서로 정렬한다.
3. **Solver** (LLM 1회, `reasoning_effort="high"`): 조문을 근거로 풀이와 `[ANSWER]: (X)`를 쓴다.
   - 답이 비면(대개 reasoning이 4096 토큰을 다 쓴 경우) reasoning 없는 **Backup Solver**가 다시 푼다 (+1회).
4. **Verifier** (LLM 1회): 보기마다 조문 번호를 들어 참/거짓을 판정하고, 계산을 다시 한다. 빠진 근거가 있으면 검색 질의를 낸다.
5. **Judge** (Verifier가 반대할 때만, LLM 1회): 필요하면 빠진 근거를 다시 검색해 붙인다. 그다음 Solver 풀이와 Verifier 비판을 비교해 최종 답을 정하고, (Solver, Verifier, Judge) 다수결로 확정한다. 동률이면 Judge의 답을 쓴다.

## 과제 규칙

- 모든 LLM 호출은 `solar-mini4-260922`, `max_tokens ≤ 4096`(reasoning 포함), temperature 0이다.
- 문항당 LLM 호출은 최대 5회이고 `CallBudget`이 강제한다. 인덱스 생성에는 LLM 호출이 없다 (임베딩만 씀).
- 네트워크 오류로 같은 요청을 재시도하는 경우는 1회로 센다.
- API 키는 코드와 저장소에 없다.

## 결과 (`results/`, `logs/`)

| 데이터 | 실행 | 정확도 | 평균 |
|---|---|---|---|
| `ewha_test_full.csv` (150문항) | 3회 (`resp_ewha_r1~3`) | 98.0 / 99.3 / 98.0 | 98.4 (오답 7/450) |
| `test_samples_ewha.csv` (교수님 예시 12문항) | 10회 (`resp_testsamples_ewha_t1~10`) | 100% 7회, 91.7% 2회, 83.3% 1회 | 96.7 (오답 4/120) |

- 문항당 LLM 호출: 150문항에서 3회 432번, 4회 18번 (450문항 중). 교수님 예시에서는 5회까지 간 적이 있다.
- 같은 설정도 실행마다 150문항 중 몇 문항씩 답이 바뀐다 (temperature 0이어도 API 출력과 임베딩이 조금씩 다름).
- 이 설정은 위 150문항과 12문항을 보면서 고른 것이라, 처음 보는 문제에서는 정확도가 이보다 낮을 수 있다.
- 3회차는 네트워크 오류가 난 10문항만 다시 실행한 결과를 합친 것이다.
