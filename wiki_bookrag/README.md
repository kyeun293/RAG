# Wikipedia-KB BookRAG (MMLU-Pro style questions)

taein_BookRAG(이화 학칙용)의 파이프라인 뼈대를 위키피디아 KB(`collect_wiki_v2.py` 출력)용으로 옮긴 버전.

## 실행 순서
```bash
export UPSTAGE_API_KEY=...                       # 또는 .env (ZIP에 넣지 말 것)

# 0) 규모 확인 (쓰기/API 없음)
python build_index.py --kb wiki_kb_full --out index/full --stats

# 1) 소규모 시험: 트리 + BM25만 (API 없음)
python build_index.py --kb wiki_kb_full --out index/dbg --domains Law --max-docs 200 --no-embed

# 2) 전체 색인 (임베딩은 shard 단위로 이어서 실행 가능)
python build_index.py --kb wiki_kb_full   --out index/full
python build_index.py --kb wiki_kb_filter --out index/filter

# 3) 실행 / 평가
python run.py --input data/test_samples.csv --output responses.csv --index-root index/full
python eval.py responses.csv data/test_samples.csv
```

## 비교 실험용 스위치 (run.py)
| 옵션 | 의미 |
|---|---|
| `--mode llm_only` | 검색 없음, LLM 1콜 (reference) |
| `--kg none` | 청크 dense+BM25만 (baseline RAG) |
| `--kg meta` (기본) | + 메타데이터 그래프 PPR |
| `--domain-mode all` | 카테고리 분류 안 쓰고 5개 도메인 전부 검색 |
| `--reasoning low/medium/high/off` | Solar reasoning_effort (기본 none) |
| `--ewha-dir ../taein_BookRAG` | formulator가 "Ewha"로 분류한 문제는 학칙 BookRAG로 라우팅 |

full / filter KB는 `--out`(색인 폴더)만 달리하면 서로 덮어쓰지 않는다.

### filtered ↔ full 임베딩 재사용 (토큰 절약)
filtered가 full의 부분집합이면 한쪽만 임베딩하고 다른 쪽은 벡터를 복사한다. 같은 도메인 폴더에서 청크 텍스트가 완전히 같은 것만 복사하고, 나머지만 API로 보낸다. 청크 설정(config의 CHUNK_*)을 바꾸지 말 것.
```bash
python build_index.py --kb wiki_kb_filtered --out index/filtered                       # 먼저 (실험 시작용)
python build_index.py --kb wiki_kb_full --out index/full --reuse-from index/filtered   # 차이만 임베딩
```
순서를 바꿔도 된다 (`filtered`를 `--reuse-from index/full`로 만들면 API 호출 0). 로그의 `reuse: X/Y chunks copied`로 확인.

## 구조
- `wiki_tree.py` : manifest + raw JSON → 문서 트리 (article → heading path → chunk). References/See also 등 제외, 작은 섹션은 병합(`[Heading]` 유지), 긴 섹션은 문단/문장 경계에서 분할.
- `lexical.py` : 영어 BM25 (scipy sparse, 질의 시 문서 루프 없음).
- `graph_meta.py` : LLM 없는 그래프. 엔티티 = 문서 제목 + outline/category hub, 간선 = manifest `sources`, GT-link = 문서 → 그 문서의 chunk들.
- `retrieve.py` : Formulator(도메인+엔티티+검색질의, 1콜) → 예측 도메인 인덱스만 로드 → dense(option-aware)+BM25 → PPR → Skyline → 답변(1콜). 문제당 2콜(Ewha 라우팅 시 3콜), 상한 5콜은 `CallBudget`이 강제.
- `ewha_bridge.py` : 기존 학칙 코드를 모듈 이름 충돌 없이 불러오는 어댑터.

## 테스트 (API 불필요)
```bash
python tests/smoke_test.py
python tests/test_ewha_bridge.py ../taein_BookRAG
```

## API 한도 / 비용 메모
- 모델: 채팅은 `solar-mini4-260922`, 임베딩은 `solar-embedding-2-passage/query`(Embedding 2, 1,024차원). `embedding-passage/query` 별칭은 deprecated 된 Embedding 1(4,096차원)을 가리키므로 쓰지 말 것.
- `config.py`의 `RPM_LIMIT/TPM_LIMIT`(채팅, 기본 90 / 45,000)과 `EMBED_RPM_LIMIT/EMBED_TPM_LIMIT`(임베딩, 기본 90 / 270,000)을 `llm.py`가 따로 지켜서 429가 거의 안 난다. 한도가 다르면 config 값만 바꾸고, 끄려면 `None`.
- 색인 시간 ≈ (총 글자 수 ÷ 4) ÷ 임베딩 TPM. 먼저 `build_index.py --stats`로 글자 수를 확인하고, `--domains Law --max-docs 50`으로 실제 속도를 재 볼 것.
- 색인은 shard 단위로 이어서 실행 가능 (중단 후 같은 명령 재실행).
- run.py는 API 에러가 나면 해당 문제를 기본 답(A)으로 채우고 로그에 `error`를 남긴다. 실행 후 로그에서 `error`/`fallback`을 확인하고 `--resume`으로 재실행.
- 컨텍스트를 줄이면(config `MAX_CONTEXT_CHARS`, `CONTEXT_NODES`) 질의당 채팅 토큰이 줄어 TPM에 덜 걸린다.

## RAG가 closed-book보다 낮을 때 (분석 / 튜닝)
```bash
python run.py --mode llm_only --input data/test_samples.csv --output base.csv --log logs/base.jsonl
python run.py --input data/test_samples.csv --output rag.csv --log logs/rag.jsonl --index-root index/full
python analyze_logs.py --input data/test_samples.csv --base logs/base.jsonl --rag logs/rag.jsonl
```
두 실행은 프롬프트(`--answer-style`)와 `--reasoning`을 반드시 같게. 튜닝 스위치: `--context-nodes 3`, `--max-context-chars 6000`,
`--option-aware 0`, `--min-score t`(검색 점수가 낮으면 closed-book), `--answer-style verify`, `--reasoning low|medium|high`.

`--max-rag-chars t` : t자보다 긴 프롬프트(지문/시나리오형)는 검색 없이 closed-book으로 답한다 (분류 호출도 생략 → 1콜).
`analyze_logs.py`가 길이 구간별 정확도와 t별 정확도를 로그만으로 시뮬레이션해서 보여준다.
평가 CSV에 `category`(또는 `source`) 컬럼이 있으면 도메인별 정확도와 도메인 분류 정확도가 같이 나온다.

## 분석 결과 반영 (mmlu_pro_subset 1,977문제, closed-book 64.9% vs RAG 62.9%)
- 분류 agent가 "Other"로 보낸 21%와 엉뚱한 도메인으로 보낸 6%에서 손실이 컸다 → `--other-policy closed`(기본): Other/미분류는 검색 없이 closed-book. 분류 프롬프트에 도메인별 설명을 추가.
- law만 RAG가 도움(+4.3%p), philosophy/history/business는 손해 → `--rag-domains Law`(필요하면 Psychology 추가): 그 도메인만 검색, 나머지는 closed-book.
- 빠른 실험: `py make_dev_sample.py --input mmlu_pro_subset.csv --output dev300.csv` (도메인당 60문제 층화 표본) 후 같은 파일로 변형들을 비교.
