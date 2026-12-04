# MMLU-Pro B1 (Naive RAG)

MMLU-Pro 5개 분야용 B1. KB만 바꿔 B1-T(교재 45종), B1-W(Wikipedia full), B1-TW(둘 다)를 같은 코드로 실행한다.
설계 근거는 PROJECT_CONTEXT §7·§8(12/03 확정)이다.

## 설정 (B0와 다른 점은 context뿐)

| 항목 | 값 | 출처 |
|---|---|---|
| system prompt | yeeun `LLM_ONLY_SYSTEM` + `"Retrieved passages are given as background; ... rely on your own expert knowledge."` | yeeun `openstax_BookRAG/retrieve.py` (d5a7244). 테스트가 원문과 대조 |
| user prompt | `Context:\n[1] ...\n\n[2] ...\n\nQuestion:\n{prompt}\n\nValid options: {letters}` | base_taein `run.py` |
| 청킹 | 문서별 `chunk_fixed(text, 500, 100)`, 문서 경계 안 넘음, 제목 안 붙임 | base_taein `retriever.py` 함수를 그대로 import |
| 검색 | prompt 전체(선택지 포함)를 `solar-embedding-2-query`로 임베딩, 코사인, 전체 top-5 | base_taein |
| 생성 | `solar-mini4-260922`, 문제당 1회, temperature 0, `reasoning_effort="none"`, `max_tokens` 4096 | base_taein `llm.chat()`를 그대로 호출 |
| 답 파싱·fallback | `option_letters`, `extract_letter`, fallback `A` | base_taein `utils.py` |

base_taein 코드는 수정하지 않고 import만 한다(`config.py`가 `base_taein/`을 `sys.path`에 추가).
API 키는 base_taein과 같이 `UPSTAGE_API_KEY` 환경변수나 `base_taein/.env`에서 읽는다.

base_taein과 다르게 한 부분(결과에 영향 없는 실행 안정성):
- 임베딩: 4,096청크 단위 shard로 중간 저장하고, 429·연결·5xx 오류는 재시도한다. 끊기면 같은 명령을 다시 실행하면 이어진다.
- 채팅: `llm.chat()` 호출을 같은 오류에 대해 최대 6회 다시 시도한다. 응답을 받지 못한 재요청은 새 LLM 호출로 세지 않으며(`llm_calls`=1), 시도 횟수는 로그의 `api_attempts`에 남긴다. yeeun B0도 429를 재시도했다.

## 실행 순서 (airlab)

```bash
cd base_taein/mmlu_b1
pip install -r requirements.txt

# 0) 오프라인 점검 (API 호출 없음)
python tests/test_offline.py

# 1) 텍스트 추출 → data/docs_<kb>.jsonl, data/extract_report_<kb>.json
python extract.py --kb textbooks \
    --corpus-dir /home/airlab/nlp_rag_project/corpus \
    --openstax-dir <Drive corpus/openstax/raw/를 받은 폴더>
python extract.py --kb wiki --wiki-dir <yunseo 브랜치 0e819a2의 wiki_bookrag/wiki_kb_full>

# 2) 인덱스 → index/<kb>/{chunks.jsonl, docs.jsonl, vectors.npy, build_meta.json}
python build_index.py --kb textbooks --limit-docs 1 --index-dir index/_smoke   # API 확인용
python build_index.py --kb textbooks --workers 2
python build_index.py --kb wiki --workers 2        # 수 시간. 끊기면 같은 명령으로 재개

# 3) 소규모 검증 → 전체
python run.py --kb textbooks --input eval_data/test_samples_mmlu13.csv --output results/b1_t_ts13.csv
python run.py --kb textbooks --input ../data/mmlu_pro_subset.csv --output results/b1_t.csv --workers 8
python run.py --kb textbooks --input ../data/mmlu_pro_subset.csv --output results/b1_t.csv --workers 8 --resume  # 오류 문항만 재실행
python ../../eval.py results/b1_t.csv ../data/mmlu_pro_subset.csv

# 4) B0와 대응 비교 (B0 = yeeun logs/resp_mmlu_pro_full_llm.jsonl)
python compare.py --gold ../data/mmlu_pro_subset.csv \
    --a B0=<yeeun 로그 경로> --b B1-T=logs/b1_t.jsonl
```

`run.py`는 마지막에 호출 수, fallback·오류·파싱 실패 수, 검색 청크의 KB 비율(TW), 분야별 정확도를 출력한다.
로그(`logs/<출력명>.jsonl`)에는 문항별 검색 청크(출처·위치·점수·본문), 원문 응답, 정답 여부가 있고,
`logs/<출력명>.meta.json`에는 Git 커밋, prompt와 해시, 인덱스 빌드 정보가 있다.

## 텍스트 추출 규칙 (`extract.py`)

| 형식 | 대상 | 꺼내는 부분 |
|---|---|---|
| OpenStax JSON | 24종 | 목차(`tree`) 순서의 `pages` HTML, `div[data-type=page]` |
| PDF | L03(2권), L04, L05, L08, L20, PS05, PS07, B10, B11, B13, B14, PH02, PH05–PH08, H04(3권) | pypdfium2 페이지 텍스트 |
| Manifold API JSON | PS03, PS10 | `collection_index.json`의 `order` 순서, `data.attributes.body` HTML |
| Quarto HTML | PS15 | `order` 순서, `main#quarto-document-content` |
| XHTML | PS09 | `<body>` |
| Wiki JSON | wiki_kb_full | `query.pages[0].extract` |

- 지우는 것: L09 전체, L03/L04/L05/L08 표지(`config.COVER_PAGES`, 1쪽으로 가정), HTML의 `script/style/head`,
  PDF의 반복 머리말·꼬리말과 쪽 번호. 그 밖의 본문(연습문제, 참고문헌, 판권면 포함)은 지우지 않는다.
- PDF 머리말·꼬리말 규칙: 페이지 앞뒤 2줄 중, 숫자나 로마 숫자 쪽 번호가 줄 처음이나 끝에 있고
  쪽 번호를 지운 형태가 3쪽 이상에서 반복되는 줄. 혼자 있는 쪽 번호는 항상 지운다.
  지운 패턴과 횟수, 예시는 `extract_report_textbooks.json`의 `removed_patterns`에 남는다.
- PDF 줄끝 하이픈(pdfium의 U+FFFE)은 앞뒤 단어를 붙인다(`English-language` → `Englishlanguage`처럼 원래 하이픈도 빠진다).
- `<math>`는 `alttext`로 바꾼다. 블록 요소 경계는 줄바꿈, 줄 안의 공백은 하나로 줄인다.
- 원본 해시: OpenStax는 `openstax_sha256.json`(Drive OpenStax README 표), 추가 21종은 corpus `manifest.json`·
  `collection_index.json`의 SHA-256과 대조하고, 다르면 중단한다.
- Wiki: manifest 행 23,165개 중 `raw_file`이 겹치는 99행은 한 번만 읽는다(이 행들은 `retrieved_at`만 다르다).
  pageid가 같은 기사는 revid가 큰 사본 하나만 남기고(같으면 `raw_file` 정렬상 첫 사본), 원래 분야는 `domains`에,
  버린 사본은 `extract_report_wiki.json`의 `dropped_copies`에 남긴다. OUTLINE 파일은 manifest에 없어서 읽지 않는다.

## 검증 상태

이 작업 공간에서 확인한 것 (API 키 없음):
- 실제 원본 샘플로 추출: OpenStax 1권(Business Law I Essentials 2e), PS03 1섹션, PS15 1쪽, PS09, PH07, wiki_kb_small 250개.
  다섯 파일 모두 SHA-256이 README·manifest와 일치했다.
  PS09 984K자, PS15 1쪽 22K자로 manifest/collection_index의 텍스트 양과 비슷하다.
  PH07의 머리말·꼬리말 80줄(예: `PHILOSOPHY OF MIND 25`, `22 FUNCTIONALISM`)이 지워졌다.
- wiki_kb_full manifest로 중복 수치 재계산: 고유 파일 23,066, pageid 22,068, 중복 기사 921(파일 1,919, 추가 사본 998),
  revid 같음 871·다름 50.
- `tests/test_offline.py`(가짜 API): 청킹, shard 중단·재개, 두 인덱스 top-k 병합, prompt·호출 설정, 문항당 1회 호출,
  출력 형식, 공식 `eval.py` 채점, `--resume`.
- `compare.py`: yeeun B0 65.5%와 기존 BookRAG 62.9%를 그대로 재현.

airlab에서 확인한 것 (2026-12-03, Python 3.10, pypdfium2 5.15.2, pandas 2.3.3):
- `tests/test_offline.py` 31개 항목 통과(yeeun 브랜치 prompt 대조 포함).
- `extract.py --kb textbooks`: 문서 48개, 69,315,190자. L09는 읽지 않음(`excluded_final`).
- SHA-256: 48개 파일 모두 일치(대용량 7개 PS07, B10, B11, B14, H04 3권 포함).
- 표지: L03(2권)/L04/L05/L08의 1쪽을 이미지로 확인했고 모두 표지 그림이다. `config.COVER_PAGES` 유지.
- PDF 20개의 `removed_patterns`: 대부분 쪽 번호와 "장 제목 + 쪽 번호" 머리말·꼬리말이다.
  아래 본문 조각도 함께 지워졌으나 양이 작고(약 40줄) 숫자·기호 조각이라 규칙은 그대로 두고 기록만 한다.

  | 파일 | 지워진 본문 | 예시 | 줄 수 |
  |---|---|---|---|
  | PH02 | 증명 줄 | `1 (A ∧ B) ∨ (A ∧ C )`, `1 A`, `m □A`, `15 L` | 약 17 |
  | B10 | 표 숫자 행 | `1 1 0 0`, `4 64 16 12 42`, `2015 348 360` | 약 15 |
  | B14 | 그래프 축 숫자 | `0 137 170`, `140 160 180 200` | 약 7 |
  | PH02, B14 | 장 시작 제목 줄 | `CHAPTER 1`, `PART I`, `Chapter 1` | 약 64 |

  전체 패턴과 예시는 `data/extract_report_textbooks.json`(gitignore, 같은 명령으로 재생성)에 있다.

- 실제 API(2026-12-03~04): 임베딩 차원 1,024. 응답 헤더 기준 한도는 임베딩 100 RPM·300,000 TPM,
  채팅 100 RPM·1,000,000 TPM(따로 계산). 임베딩은 `--workers 2`에서 TPM 한도에 닿아 429를 받으며
  분당 약 2,500청크로 진행한다(재시도는 로그에 남지 않음).
- 교재 인덱스: 문서 48개 → 청크 173,301개, 약 70분. 벡터 NaN 없음, 모두 정규화.
- 13문항(`eval_data/test_samples_mmlu13.csv`, B1-T): 문항당 LLM 1회, fallback·오류·파싱 실패 0,
  API 재시도 0, 문항당 top-5 모두 채움, 공식 `eval.py` 69.2%(9/13). 13문항이라 성능 판단용은 아니다.
- `extract.py --kb wiki`: manifest 23,165행 → 문서 22,068개, 393,234,342자. 반복 행 99, 중복 기사 921
  (revid 같음 871·다름 50), 버린 사본 998, 빈 본문 0. 다른 revid 사본은 모두 최신 판을 남김.
- Wiki 인덱스: 문서 22,068개 → 청크 988,535개, 약 6시간 10분(재시작 없음). 벡터 4.05GB, NaN 없음, 모두 정규화.
- 비용: 임베딩(교재+Wiki 인덱스, 확인 호출 포함) 합계 $2.64. `solar-mini4` 채팅은 0원으로 청구됨.

## 결과 (1,977문항, `../data/mmlu_pro_subset.csv`)

코드 커밋 `2a2ddcf`. `meta.json`의 `-dirty`는 실행이 만든 로그 파일(untracked) 때문이며 코드 변경은 없다.
B0 = yeeun `openstax_BookRAG/logs/resp_mmlu_pro_full_llm.jsonl`(65.5%). 차이는 `compare.py`(대응 bootstrap 95% CI, McNemar).

| 실행 | 정확도 | B0 대비 | 95% CI | McNemar p | 파싱 실패(fallback) | 오류 |
|---|---:|---:|---|---:|---:|---:|
| B1-T (`results/b1_t.csv`) | 62.0% | −3.5 | [−5.5, −1.6] | 0.0007 | 18 | 0 |
| B1-W (`results/b1_w.csv`) | 63.3% | −2.2 | [−4.1, −0.3] | 0.034 | 9 | 0 |
| B1-TW (`results/b1_tw.csv`) | 64.0% | −1.5 | [−3.4, +0.4] | 0.16 | 12 | 0 |

| 분야 | B0 | B1-T | B1-W | B1-TW |
|---|---:|---:|---:|---:|
| Business (400) | 80.2 | 76.0 | 76.5 | 76.0 |
| History (377) | 60.5 | 57.8 | 51.5 | 54.4 |
| Law (400) | 48.5 | 46.2 | 51.7 | 53.0 |
| Philosophy (400) | 64.8 | 57.8 | 61.0 | 60.8 |
| Psychology (400) | 73.2 | 72.0 | 75.2 | 75.5 |

- 모든 실행에서 문항당 LLM 1회. B1-T 대 B1-W 차이 +1.3%p는 유의하지 않다(p=0.22).
- B1-TW 검색 청크 비율: 교재 43.7%, Wiki 56.3%(Wiki가 텍스트 양은 약 6배지만 검색 몫은 절반 수준).
  B1-TW는 B1-T보다 +2.0%p(p=0.039), B1-W보다 +0.7%p(p=0.46).
- 파싱 실패는 검색 passage가 맞지 않을 때 보기를 고르지 않고 `[ANSWER]: None of the above (insufficient context)`처럼
  답한 경우다(B0는 5건). system prompt의 "otherwise rely on your own expert knowledge"에도 생긴다. B1은 튜닝하지 않으므로 기록만 한다.

B0 실행 간 변동(yeeun `d5a7244` `--mode llm`을 수정 없이 재실행, 2026-12-04, worker 6):
- 재실행도 65.5%. 그러나 240문항(12%)의 정오가 바뀌었다(120↔120). 분야별로는 최대 3.7%p 움직였다
  (Psychology 73.2 → 77.0, McNemar p=0.017). 같은 설정에서도 분야별 3~4%p 차이와 p<0.05가 우연히 나온다.
- 따라서 B1의 문항별 "도움/손해"(B1-T 168/237) 중 상당수는 실행 간 변동이며, 둘 중 나은 쪽을 고른 상한(74%)은
  과대평가다. 재실행 B0 기준 비교도 원래 B0 기준과 같은 결론이다(B1-T −3.5, p=0.0005; B1-W −2.2, p=0.032;
  B1-TW −1.5, p=0.16).
- History 하락(B1-W −9.0%p): B0 두 실행 모두 맞힌 문항 중 B1-W가 틀린 비율이 History 24%(50/210)로
  다른 분야(Business·Psychology 7%, Philosophy 17%, Law 19%)보다 크고, B1-T(16%)보다도 크다.
  틀린 문항과 맞힌 문항의 top-1 점수 차이는 없고(0.623 대 0.626), 답 거부도 원인이 아니다.
  사료형(History의 63%)과 그 밖의 문항 모두 떨어진다. 사례 12개를 보면 주제는 맞지만 정답 근거가 없는
  Wiki 문서의 사실이 오답 보기 쪽으로 이끈다(예: "lacked currency" → "a system of money"). 정성 관찰이다.
- 재실행 파일은 `RAG_yeeun/base_taein/openstax_BookRAG/{results,logs}/resp_mmlu_pro_full_llm_rerun1.*`(yeeun 브랜치에는 커밋하지 않음).
