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

## reasoning을 켰는데 fallback이 늘 때
추론 토큰이 `max_tokens`(4096) 안에 포함돼서 최종 `[ANSWER]` 줄이 안 나오는 경우다. 로그의 `trace.answer_call.finish_reason`이 `length`인지,
`reasoning_tokens`가 4096에 가까운지 확인. `config.RETRY_ON_NO_ANSWER=True`(기본)이면 답을 못 읽었을 때 reasoning을 끈 짧은 호출로 1번 재시도한다
(문제당 호출 +1, 상한 5 이내). `--reasoning low`가 `medium`보다 안전하다.

## 교재 KB (12/12 추가, `KB_SOURCES = "wiki+tb"`)

Wikipedia KB와 함께 교재 45종(OpenStax 24 + 외부 공개 교재 21)을 검색한다. 인덱스는 새로 만들지 않고
팀 전처리 결과(wiseji 브랜치 `base_taein/mmlu_bookrag`, 커밋 `a2cffa7`)를 그대로 읽는다(`textbook_index.py`).

- 인덱스 받기: Drive `NLP_RAG_Project/kb/mmlu_bookrag_v2_preprocessed/index/textbooks/`
  (`chunks.jsonl`, `vectors.npy`, `bm25.npz`, `bm25_vocab.json`, `docs.jsonl`, `entities.json`, `build_meta.json`, 약 420MB)
  → `wiki_bookrag/../textbook_index/`에 둔다(다른 위치면 환경변수 `TEXTBOOK_INDEX_DIR`).
  같은 Drive 폴더의 `SHA256SUMS`로 확인한다(12/12 7개 파일 일치).
- 원본(raw) 위치
  - 외부 교재 21종: Drive `corpus/raw` https://drive.google.com/drive/folders/1c0k4LeMUxbU4xSSmn4ApYDD-ZIDUzjYu (manifest 2026-12-02, 파일 SHA-256이 manifest와 일치함을 12/12 확인)
  - OpenStax 24종: https://openstax.org (CC BY 4.0), 다운로드 2026-12-03 (Drive `corpus/openstax/raw/`)
- 인덱스: 76,504 chunk(최대 1,200자), `solar-embedding-2-passage` 1,024차원, BM25(k1 1.2, b 0.75).
  임베딩 입력은 `책 > 장 > 절` breadcrumb + 본문.
- 검색 시 제외(`textbook_index.DROP_SECTION`): 연습문제·문제·해답 절(Review Questions, Problem Set,
  Exercise solutions, Self-Check 등) 4,426 chunk. 원본 단계 제외: L09 전체, L03/L04/L05/L08 표지.
- 도메인: 팀 `docs.jsonl` 분류(Law 10, Psychology 10, Business 15, Philosophy 6, History 7 문서).
  formulator가 고른 도메인의 Wiki와 교재를 함께 검색해 한 순위로 합친다.
- benchmark 문제·정답은 KB에 없다(교재 본문만 사용).

검색 품질(dev300, 같은 formulator 계획, LLM judge 0~2): Wiki 1.44 → Wiki+교재 1.60 (문항별 +53/−21).

### 외부 교재 21종

| ID | 도메인 | 제목 | 출처 URL | 라이선스 |
|---|---|---|---|---|
| L03 | law | Torts: Cases and Context, 2e v2.1 | https://ericejohnson.com/projects/tcc/ | CC BY-SA 4.0 |
| L04 | law | Criminal Law: An Integrated Approach, 2e | https://www.cali.org/sites/default/files/FINAL-Ristroph-CrimLaw2d-Dec2024.pdf | CC BY-NC-SA 4.0 |
| L05 | law | Criminal Procedure: A Free Law School Casebook | https://www.cali.org/sites/default/files/Final-CriminalProcedure-Vol1-Vol2-combined_0.pdf | CC BY-NC-SA 4.0 |
| L08 | law | Liberty, Equality, and Due Process, 3e | https://www.cali.org/sites/default/files/Robson-3dEdition-Liberty-Equality-and-Due-Process.pdf | CC BY-NC-SA 4.0 |
| L20 | law | Introduction to Legal Philosophy | https://munispace.muni.cz/library/catalog/book/2529 | CC BY 4.0 |
| PS03 | psychology | Cognitive Psychology | https://manifold.open.umn.edu/projects/cognitive-psychology | CC BY-NC-SA 4.0 |
| PS05 | psychology | Principles of Learning and Behavior | https://wsu.pressbooks.pub/principles-of-learning-and-behavior/open/download?type=mpdf | CC BY-NC-SA 4.0 |
| PS07 | psychology | Principles of Social Psychology – 1st International H5P Edition | https://opentextbc.ca/socialpsychology/open/download?type=pdf | CC BY-NC-SA 4.0 |
| PS09 | psychology | Fundamentals of Psychological Disorders, 4th edition (August 2026) | https://wsu.pressbooks.pub/abnormal-psych/open/download?type=xhtml | CC BY-NC-SA 4.0 |
| PS10 | psychology | Research Methods in Psychology, UNI Edition | https://manifold.open.umn.edu/read/research-methods-in-psychology-uni-edition | CC BY-NC-SA 4.0 |
| PS15 | psychology | Principles of Psychological Assessment | https://isaactpetersen.github.io/Principles-Psychological-Assessment/ | CC BY 4.0 |
| B10 | business | Operations Management | https://openlibrary-repo.ecampusontario.ca/jspui/bitstream/123456789/2473/1/Operations-Management-1762261500.pdf | CC BY-NC-SA 4.0 |
| B11 | business | Strategic Management (VTechWorks 2020) | https://vtechworks.lib.vt.edu/items/d0db687c-01d8-4efd-b93c-d51ba70d9877 | CC BY-NC-SA 3.0 |
| B13 | business | Principles of Managerial Economics (Saylor adapted edition) | https://resources.saylor.org/wwwresources/archived/site/textbooks/Principles%20of%20Managerial%20Economics.pdf | CC BY-NC-SA 3.0 |
| B14 | business | OpenIntro Statistics, 4e (screen-reader PDF) | https://www.openintro.org/book/os/ | CC BY-SA 3.0 |
| PH02 | philosophy | forall x: Calgary, Fall 2021+ | https://forallx.openlogicproject.org/forallxyyc-f21.pdf | CC BY 4.0 |
| PH05 | philosophy | Introduction to Philosophy: Ethics | https://press.rebus.community/intro-to-phil-ethics/open/download?type=pdf | CC BY 4.0 |
| PH06 | philosophy | Introduction to Philosophy: Epistemology | https://press.rebus.community/intro-to-phil-epistemology/open/download?type=pdf | CC BY 4.0 |
| PH07 | philosophy | Introduction to Philosophy: Philosophy of Mind | https://press.rebus.community/intro-to-phil-of-mind/open/download?type=pdf | CC BY 4.0 |
| PH08 | philosophy | Introduction to Philosophy: Philosophy of Religion | https://press.rebus.community/intro-to-phil-of-religion/open/download?type=pdf | CC BY 4.0 |
| H04 | history | Western Civilization: A Concise History, Version 3.0 (May 2024) | https://openoregon.org/western-civilization/ | CC BY-NC-SA 4.0 |

### OpenStax 24종 (CC BY 4.0)

| 도메인 | 제목 | 버전 |
|---|---|---|
| law | American Government 4e (https://openstax.org/details/books/american-government-4e) | 1b83d64 |
| business | Business Ethics (https://openstax.org/details/books/business-ethics) | eab8fda |
| law | Business Law I Essentials 2e (https://openstax.org/details/books/business-law-i-essentials-2e) | 0502c9f |
| business | Entrepreneurship (https://openstax.org/details/books/entrepreneurship) | a299e6d |
| history | Introduction to Anthropology (https://openstax.org/details/books/introduction-anthropology) | 52021fd |
| psychology | Introduction to Behavioral Neuroscience (https://openstax.org/details/books/introduction-behavioral-neuroscience) | 6164a76 |
| business | Introduction to Business 2e (https://openstax.org/details/books/introduction-business-2e) | 78c9e7a |
| law | Introduction to Intellectual Property (https://openstax.org/details/books/introduction-intellectual-property) | 6dad547 |
| philosophy | Introduction to Philosophy (https://openstax.org/details/books/introduction-philosophy) | f1c2fbd |
| law | Introduction to Political Science (https://openstax.org/details/books/introduction-political-science) | 1550a68 |
| psychology | Introduction to Sociology 3e (https://openstax.org/details/books/introduction-sociology-3e) | ab8839c |
| business | Introductory Business Statistics 2e (https://openstax.org/details/books/introductory-business-statistics-2e) | 1f6a358 |
| psychology | Lifespan Development (https://openstax.org/details/books/lifespan-development) | 447a1bf |
| business | Organizational Behavior (https://openstax.org/details/books/organizational-behavior) | f2b7496 |
| business | Principles of Economics 3e (https://openstax.org/details/books/principles-economics-3e) | d5cadb4 |
| business | Principles of Finance 2e (https://openstax.org/details/books/principles-finance-2e) | e3e5135 |
| business | Principles of Accounting, Volume 1: Financial Accounting (https://openstax.org/details/books/principles-financial-accounting) | 2165bf6 |
| business | Principles of Management (https://openstax.org/details/books/principles-management) | f2b7496 |
| business | Principles of Accounting, Volume 2: Managerial Accounting (https://openstax.org/details/books/principles-managerial-accounting) | 2165bf6 |
| business | Principles of Marketing (https://openstax.org/details/books/principles-marketing) | c9cc191 |
| psychology | Psychology 2e (https://openstax.org/details/books/psychology-2e) | de7e40c |
| history | U.S. History (https://openstax.org/details/books/us-history) | 4ec6fca |
| history | World History Volume 1, to 1500 (https://openstax.org/details/books/world-history-volume-1) | 0cd2916 |
| history | World History Volume 2, from 1400 (https://openstax.org/details/books/world-history-volume-2) | 0cd2916 |

## 답변 방식 (12/12, `ANSWER_MODE = "adaptive"`)

MMLU 문항(Ewha는 rule로 별도 파이프라인):
1. formulator 1회: 도메인 분류 + query rewriting(rich).
2. 첫 도메인이 Business면 단일 답변(1회, 추론이 잘리면 carry 1회).
3. 그 밖의 도메인: 학생 A(passage 있음) + 학생 B(passage 없음).
   - 둘 다 답하고 같음 → 종료.
   - 둘 다 답하고 다름 → 선생님이 reasoning none으로 선택(1회).
   - 한 명만 답함 → 그 답.
   - 둘 다 잘림 → 두 잘린 추론을 넘겨 답만 고르는 carry 1회.
4. 최대 4회/문항(규칙 5회 이하), `max_tokens` 4096.

| 설정 | dev300 | holdout300 |
|---|---:|---:|
| 단일 답변, Wiki | 71.0% | 76.0% |
| 단일 답변, Wiki+교재 | 70.7% | - |
| adaptive v1 (도메인별 선생님·최종확인) | 68.0% | - |
| **adaptive v2, Wiki+교재 (기본값)** | **74.0%** | **78.7%** |
| adaptive v3 (v2 + 잘린 학생 carry 재확인) | 70.0% | - |

v2 vs 단일(Wiki): dev+holdout 600문항 +47/−30(McNemar p=0.07). 같은 설정 재실행 차이가 ±3~4%p라 300문항 단위 비교는 주의.

### 전체 데이터셋 결과 (12/12, 2,127문항, 기본값 설정)

```
python run.py --input all_questions.csv --output full_v2.csv --log logs/full_v2.jsonl --ewha-dir <Ewha 파이프라인 폴더> --workers 8
```

| 구분 | 문항 | closed-book 1회 호출 | adaptive v2, Wiki+교재 |
|---|---:|---:|---:|
| law | 400 | 45.5% | 64.0% |
| psychology | 400 | 73.3% | 81.5% |
| business | 400 | 80.3% | 85.8% |
| philosophy | 400 | 66.5% | 70.8% |
| history | 377 | 58.9% | 66.6% |
| **MMLU 합계** | 1,977 | 64.9% | **73.8%** |
| ewha | 150 | - | 100.0% |
| **전체** | 2,127 | - | **75.6%** |

- MMLU 문항별 비교: +266/−91 (McNemar p<0.001). 검색·query rewriting·교재·답변 방식을 합친 효과이며 adaptive만의 효과가 아님.
- dev300/holdout300을 뺀 1,377문항: 73.3%. 같은 실행에서 dev300 72.7%, holdout300 77.0%.
- LLM 호출: 최대 4회, 평균 3.09회/문항. fallback 5문항. 도메인 분류 정확도 91.4%(MMLU).
