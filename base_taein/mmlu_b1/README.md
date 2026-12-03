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

airlab에서 확인해야 하는 것:
1. 표지 1쪽 가정: `extract.py --kb textbooks`가 L03/L04/L05/L08의 제외 페이지 텍스트를 출력한다. 표지가 아니면 `config.COVER_PAGES`를 고친다.
2. PDF 20개 파일의 `removed_patterns`: 본문이 지워지지 않았는지 훑어보고 결과를 기록한다.
3. 대용량 7개(PS07, B10, B11, B14, H04 3권)의 SHA-256 대조 결과(Drive에서는 해시 미대조였음).
4. 실제 API로 임베딩 차원, 소요 시간, rate limit.
