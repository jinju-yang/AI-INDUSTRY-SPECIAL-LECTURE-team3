# 주사탐정 — GLP-1 게시글 사실 검증

인공지능산업체특강(캡스톤디자인) 3조. 위고비·마운자로 같은 GLP-1 계열 비만 치료 주사에 관한 블로그 글의 주장을 문장 단위로 식약처·관세청 등 공식 근거와 대조해 **근거 있음 / 판단 불가 / 근거와 모순**으로 판정한다. 화면에는 **믿어도 돼요 / 확인되지 않아요 / 믿으면 안 돼요**로 보여준다.

## 최종 구조 (Hybrid C)

```
블로그 글(본문·URL) -> 주장 선택 -> 근거 검색(BM25 0.8 + 글자 TF-IDF 0.2, top-3)
-> Azure ML 에 배포한 KLUE-RoBERTa NLI(도메인 학습) 판정
-> NLI 가 "근거 있음"이고 주장에 수치·조건·부정이 있으면 GPT-4.1-mini 가 한 번 더 확인(판정을 낮출 수 있음)
-> Safety Controller 가 오류율·연속 실패를 감시하고 자동 중지·유보
```

정확도보다 **근거가 없는데 "근거 있음"으로 잘못 판정하는 오류(위험 오류)를 줄이는 것**을 우선했다.

### 결과 (라벨 333개, 글(URL) 단위 5-fold OOF, 시드 42)

| 구조 | 정확도 | macro-F1 | "근거 있음" 정밀도 / 재현율 | 모순 정밀도 / 재현율 | 틀린 "근거 있음" | 위험 오류 |
|---|--:|--:|--:|--:|--:|--:|
| NLI 단독(임계값 최적화) | 0.697 | 0.600 | 0.669 / 0.750 | 0.417 / 0.294 | 46건 | 8건 |
| Hybrid C | 0.715 | 0.606 | 0.818 / 0.581 | 0.367 / 0.324 | 16건 (-65.2%) | 5건 (-37.5%) |

- GPT-4.1-mini 호출은 333건 중 103건(30.9%).
- 대가: "근거 있음" 재현율이 0.75에서 0.58로 내려갔고 모순 탐지(재현율 0.32)는 여전히 약하다.
- 한계: 임계값을 같은 333건의 OOF 에서 골랐고 독립된 평가 데이터가 없어 **성능은 낙관적일 수 있다**. 라벨러 일치율 73%(κ 0.56), 모순 라벨은 34개뿐이다.
- 요청 한 건 처리 시간(Azure): NLI 단독 약 0.65초, Hybrid C 약 2.9초, 감시 포함 약 3.4초.

## 시연 웹 화면

| 첫 화면 | 입력 화면 | 검증 결과 화면 |
|:-:|:-:|:-:|
| <img src="docs/images/web_1_intro.png" width="230"> | <img src="docs/images/web_2_input.png" width="230"> | <img src="docs/images/web_3_result.png" width="230"> |
| 사용 순서 안내, 글자 크기·고대비·소리 읽기 설정 | 블로그 본문을 붙여넣거나 URL 입력 | 주장별 판정과 종합 건수, 근거 출처 |

접근성(고대비 화면, 큰 글자)을 켠 모습:

| 고대비 첫 화면 | 고대비 입력 화면 | 고대비·아주 큰 글자 결과 화면 |
|:-:|:-:|:-:|
| <img src="docs/images/web_4_intro_contrast.png" width="230"> | <img src="docs/images/web_5_input_contrast.png" width="230"> | <img src="docs/images/web_6_result_contrast_large.png" width="230"> |

## 브랜치

| 브랜치 | 내용 |
|---|---|
| `feat/model-final` | 모델 실험·평가(교차검증, 합성 모순, LLM 비교, 임계값, 결합 규칙), 최종 학습·추론 |
| `feat/web-demo` | BERT 로 판정하는 시연 웹(FastAPI) |
| `feat/web-hybrid` | Hybrid C(`final_model/`, 팀원 작성)를 웹에 연동, 시연 녹화·재생, 관리 도구 |
| `feat/model-develop` | 팀원의 Hybrid C·Safety Controller 개발 |

## 빠른 시작 (시연 웹)

```
pip install -r requirements-demo.txt
python -m uvicorn webdemo.app:app --port 8000        # DEMO_ENGINE=bert(기본): 내 컴퓨터의 BERT, 외부 전송 없음
```
Hybrid C(Azure)는 `python -m webdemo.run_hybrid` 로 켠다. 키를 숨김 입력창에 붙여넣으면 환경변수로만 쓰이고 파일·로그에 남지 않는다. 자세한 내용은 아래 "Hybrid C 연동"을 본다. 키·모델 가중치는 저장소에 올리지 않는다.

## 팀

양진주(팀장·모델), 송은지(모델·시연 웹), 설하원(근거 데이터 수집), 김지유·박세은(라벨링·평가)

---

## 모델 파트 (초기 실험, feat/model-final)


파이프라인: 문장 분리 → 주장 선택(규칙) → 근거 검색(BM25 + 글자 n-gram, top-3) → 3분류(근거 있음 / 판단 불가 / 근거와 모순) → 임계값 판정 → (초기에는 Streamlit 화면, 최종은 아래 시연 웹)

## 파일
- `factcheck.py` 핵심 파이프라인 (`load_verifier()`가 BERT_PATH 유무로 BERT/TF-IDF 선택)
- `bert_verifier.py`, `finetune_nli.py` BERT 판정기와 학습 (1단계 KLUE-NLI, 2단계 도메인)
- `cv_domain.py` 글(URL) 단위 GroupKFold(5) 도메인 학습 교차검증 (OOF 평가)
- `cv_domain_syn.py` 위 실험 + 규칙 합성 모순(숫자 변경, 반의어 치환)을 학습 fold에만 추가
- `llm_judge.py` LLM 판정 (Azure OpenAI 또는 프롬프트 내보내기), `llm_run_light.py` 표준 라이브러리만 쓰는 경량 실행기
- `evaluate.py` 검색 Recall, 정확도, Macro-F1, 위험 오류(근거 없는데 근거 있음 / 놓친 모순)
- `app.py` Streamlit 화면, `labeling_app.py`·`agreement.py`·`labeling_guide.md` 라벨링 도구
- `experiments/exp_mentor_items.ipynb` Colab 통합 실험 노트북 (한국어 4종, 번역 영어 MNLI, 재검토 후보 추출)
- `docs/mentor_items_experiments.md` 한국어 vs 영어, 합성 모순, 규칙 특징 점수화 결과
- `docs/label_review_candidates.csv` 라벨 재검토 후보 69개
- `data/team_claims_v7.json` 팀 최종 라벨 333개, `corpus_team.json` 근거 문장 58개
- `data/llm_inputs_v7.json`, `llm_pred_v7.json` LLM 입력(검색 top-3)과 판정 결과
- `data/llm_syn.json` LLM이 만든 합성 모순 문장, `trans.json` 번역 결과, `final_out.json` 7개 모델 OOF 예측

## 실행
```
pip install -r requirements.txt   # kiwipiepy rank_bm25 scikit-learn streamlit transformers
set CORPUS=data/corpus_team.json
python evaluate.py data/labeled_team_agree.csv
set BERT_PATH=out/klue_model      # Colab에서 finetune_nli.py klue 로 학습 (학습된 모델은 .gitignore라 업로드 안 됨)
```
LLM 비교: `data/llm_inputs_v7.json`을 입력으로 `llm_run_light.py` 실행 (Azure OpenAI 키 필요, 키는 절대 커밋하지 않기)

## 결과 (라벨 333개, 글 단위 5-fold OOF, 임계값 0.5)
| 모델 | acc | macro-F1 | 모순 recall |
|---|---|---|---|
| KLUE-NLI만 | 0.517 | 0.335 | 0.12 |
| 도메인 학습 | 0.646~0.676 | 0.54~0.56 | 0.20 |
| 도메인 + 규칙 합성 모순 | 0.60~0.64 | 0.53~0.57 | 0.37~0.44 |
| 도메인 + LLM 합성 모순 | 0.613 | 0.542 | 0.37 |
| LLM gpt-4.1-mini (zero-shot) | 0.634 | 0.513 | 0.15 |
| 영어 번역 + MNLI 도메인 학습 | 0.562 | 0.437 | 0.07 |

- 검색 Recall@3 0.82. 시드 1회라 ±0.03 정도 변동
- 합성 모순은 모순 recall을 올리지만 정확도와 모순 precision은 내려감
- 한국어 모델이 번역 영어 모델보다 도메인 학습 후 높음
- 모순 라벨이 41개뿐이라 모순 성능은 불안정. 상세: `docs/mentor_items_experiments.md`

## 다음
- 모순 라벨 확보 (재검토 후보 69개 확정 중), 판단 불가/모순 기준 보완
- BERT + LLM 설명 결합 구조 결정

---

## 최종 추론·재학습 (feat/model-final)

| 파일 | 역할 |
|---|---|
| `hybrid_eval.py` → `docs/hybrid_eval.md`, `data/hybrid_eval.csv` | BERT+LLM 결합 규칙 a~d 오프라인 평가 (CPU, 새 학습 없음) |
| `threshold_eval.py` → `docs/threshold_eval.md`, `data/threshold_grid.csv`, 그래프 png | 근거있음/모순 임계값 격자 탐색 + 글 단위 중첩 평가 |
| `train_final.py` | 라벨 파일 전체로 도메인 학습 → `models/final` (라벨 경로는 `--labels`) |
| `verify_pipeline.py`, `verify_config.json` | `verify_post(text)` 추론, 임계값·결합 규칙은 config 프리셋에서 변경 |
| `apply_review.py` | `docs/label_review_candidates.csv` 재검토 결과를 라벨에 반영 + 변경 로그 |
| `run_all.py` | 반영된 라벨로 5시드 × GroupKFold(5) 도메인 학습, 평균±표준편차 |
| `tests/` | CPU에서 도는 테스트 (`python tests/test_verify_post.py`, `python tests/test_review_and_run_all.py`) |

### 사용 예
```python
from verify_pipeline import verify_post
for r in verify_post("마운자로는 전문의약품이라 의사 처방이 있어야 해요. 임신 중에는 맞으면 안 된다."):
    print(r["label"], r["confidence"], r["reason"], [e["id"] for e in r["evidence"]])
# 호출 시점 덮어쓰기: verify_post(text, preset="default") / verify_post(text, th_ent=0.9, th_con=0.85, combine="none")
```
반환 항목: `claim, label, bert_label, llm_label, llm_status, confidence, probs, evidence(top-3: id/text/source/score/p_ent/p_neu/p_con), reason, settings`.
`combine`이 `none`이 아니면 Azure OpenAI를 호출한다(환경변수 `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_KEY`, `AZURE_OPENAI_DEPLOYMENT`). 키가 없으면 결합 규칙을 건너뛰고 BERT 판정만 쓴다.
기존 `app.py`는 수정하지 않았다(`data/corpus.json`, `sample_post.json`을 참조하는데 이 브랜치에는 `*_glp1.json`만 있음). 연결 시 `verify_post`를 부르면 된다.

### 모델 가중치 재생성 (`models/`는 .gitignore)
GPU가 필요하다. Colab에서 런타임을 T4 GPU로 두고:
```
!git clone -b feat/model-final https://github.com/jinju-yang/AI-INDUSTRY-SPECIAL-LECTURE-team3 && cd AI-INDUSTRY-SPECIAL-LECTURE-team3
!pip -q install -r requirements.txt
!python finetune_nli.py klue          # 1단계: KLUE-NLI -> out/klue_model (최초 1회)
!python train_final.py                # 2단계: 전체 라벨 -> models/final
```
라벨이 바뀌면 `python train_final.py --labels <새 라벨 파일>` 만 다시 실행한다. 만든 `models/final`은 Drive 등에 따로 백업한다.
(브랜치는 push 이후에만 clone 가능. 그 전에는 폴더를 Drive로 올려 사용)

### 라벨 재검토 반영 → 재실험
```
python apply_review.py                      # data/team_claims_v7_reviewed.json, data/label_changes.csv 생성 (원본은 그대로)
python run_all.py --dry-run                 # 학습 없이 점검 (CPU)
python run_all.py                           # 5시드 Multi-seed, GPU 필요 -> data/run_all_results.csv, docs/run_all_results.md
python train_final.py --labels data/team_claims_v7_reviewed.json   # 최종 모델 재학습
```
재검토 CSV의 `재검토 결과/메모` 칸은 `유지` 또는 `근거 있음`/`판단 불가`/`근거와 모순`으로 **시작**해야 반영된다(뒤에 사유를 적어도 됨). 근거있음/모순으로 바꾸는 행은 정답 근거 ID(`ev`)도 필요하다(없으면 로그에 경고, 학습에서 제외).

---

## 시연용 웹 "주사탐정" (feat/web-demo)

글 본문 또는 블로그 URL을 넣으면 주장을 근거 58개와 대조해 **근거 있음 / 판단 불가 / 근거와 모순**으로 보여준다. 화면에는 처음 쓰는 사람이 알기 쉽게 **믿어도 돼요(근거 있음, ent) / 확인되지 않아요(판단 불가, neu) / 믿으면 안 돼요(근거와 모순, con)** 로 표시한다(API 값과 보고서·평가의 용어는 그대로). 판정은 학습한 BERT가 하고 LLM은 쓰지 않는다. 해설은 규칙 템플릿(숫자·단위·이상/초과 경계 불일치 언급).

```
주장 선택(factcheck.extract_claims, 최대 12개) -> 근거 top-3(BM25 + 글자 n-gram) -> BERT softmax(근거마다)
-> best_ent/best_con 이 임계값(기본 0.5) 미만이면 판단 불가, 아니면 큰 쪽
```

### 실행 (Windows)
1. 모델: Colab에서 만든 `final_model.zip`을 풀어 **`models/final_model/`**(config.json, model.safetensors, tokenizer.json, tokenizer_config.json)에 둔다. 가중치는 `.gitignore`(`models/`, `final_model.zip`)라 Git에 없다. 재생성은 위의 "모델 가중치 재생성" 참고. 모델이 없어도 화면은 뜨고, 검증 요청 시 안내 메시지가 나온다.
2. 설치: `pip install -r requirements-demo.txt` (fastapi, uvicorn, requests, beautifulsoup4, trafilatura 등)
3. 실행: `run_demo.bat` 더블클릭 또는 `python -m uvicorn webdemo.app:app --port 8000` -> http://localhost:8000
   - 임계값: `set DEMO_THRESHOLD=0.5`, 모델 폴더: `set DEMO_MODEL_DIR=...`

### API
`POST /api/verify` body `{"text": "..."}` 또는 `{"url": "https://..."}` (선택 `threshold` 0.3~0.99)
-> `{"title", "source": "text|url", "text"(본문), "claims":[{"id","text","v":"ent|neu|con","conf","why","ev":[{"n":"근거12","s":출처,"t":근거문장}]}], "n_candidates", "truncated"}`.
오류는 `{"error": "..."}` (400 입력 오류, 422 URL/본문 문제, 503 모델 없음). `GET /api/health`.

### URL 처리 (보안)
http/https, 80/443 포트만. 호스트가 가리키는 모든 IP가 공인 주소일 때만 요청(localhost·사설·링크로컬·10진/16진 표기 IP 거부), 리다이렉트마다 재검증(최대 3회), timeout 10초, 응답 2MB 제한. 네이버 블로그는 모바일 주소로 바꿔 `div.se-main-container` -> `#postViewArea` 순으로 본문을 뽑고, 그 외는 trafilatura -> bs4 휴리스틱. 본문을 못 뽑으면 "본문을 가져오지 못했어요. 글을 직접 붙여넣어 주세요".

### 테스트
`python -m pytest tests/test_webdemo.py -q` (단위 43개), `python tests/integration_webdemo.py` (실제 모델, 결과는 `docs/web_demo_test.md`).

### 한계 (화면에도 안내)
탐색적 수준이며 정확도는 약 65~70%로 오판이 있을 수 있다(333개 라벨, 일반화 추정은 OOF). 근거 코퍼스가 GLP-1 문서 58개뿐이라 다른 주제의 글은 대부분 판단 불가다. 규칙 기반 주장 선택이 정답 주장의 약 16%를 놓친다.

## Hybrid C 연동 (feat/web-hybrid)

`final_model/` 은 feat/model-develop 의 7d33164 를 고치지 않고 가져온 것이다. 웹은 `FactCheckService.verify()` 로만 부른다.

| 모드 | 판정 | 필요한 것 |
|---|---|---|
| `DEMO_ENGINE=bert` (기본) | 내 컴퓨터의 BERT. 외부 전송 없음 | `models/final_model` |
| `DEMO_ENGINE=hybrid` | Azure ML NLI + GPT-4.1-mini 선택 재검토 + Safety Controller. 뽑은 문장이 Azure 로 전송됨 | 환경변수 `AZURE_NLI_ENDPOINT`, `AZURE_NLI_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_KEY`, `AZURE_OPENAI_DEPLOYMENT` |

- 키는 환경변수로만 넣는다(`.env` 자동 로딩 없음). 하나라도 없으면 Azure 를 부르지 않고 빈 변수 이름을 알려준다.
- 중지·유보는 "확인되지 않아요"와 다른 상태(판정을 미뤘어요 / 판정이 중지됐어요)로 보여준다. 중지돼도 BERT 로 자동 전환하지 않는다.
- 감사 DB: `runtime/safety.db` (`SAFETY_DB` 로 변경). 원문은 저장하지 않는다.
- 관리: `python -m webdemo.admin status | recover | report <request_id>`. 서버 컴퓨터에서만 실행하며 서비스용 관리자 인증은 아니다.

### 시연 영상용 녹화·재생

1. `python -m webdemo.record` : `webdemo/demo_candidates.json` 의 후보를 실제 엔진에 돌려 기대대로 판정된 문장으로 시연 글을 만들고 결과를 저장한다.
2. 서버를 켤 때 `DEMO_REPLAY=runtime/demo_cache_<엔진>.json` : 같은 글을 넣으면 저장한 결과를 그대로 보여준다. 다른 글은 실시간 판정.

판정값을 손으로 적지 않는다. 고른 문장은 잘 맞힌 예시라서 정확도로 말하면 안 된다.
bert 로 처음 녹화했을 때 후보 17개 중 11개가 기대대로였고, "약국이 아니어도 개인이 남은 마운자로를 팔 수 있어요"는 "믿어도 돼요"로 틀렸다.

### 알려진 한계

- Safety Controller 가 문장을 한 건씩 처리해 GPT 까지 가는 문장이 많으면 느리다.
- 연속 3번 실패하면 전체가 중지되고 서버를 다시 켜도 유지된다.
- "GLP-1" 의 1 이 숫자로 분류돼 GPT 재검토 대상이 된다(팀원 평가 수치와 맞추려고 고치지 않음).
- 실제 Azure 호출은 2026-12-05 에 `python -m webdemo.run_hybrid` 로 확인했다(녹화 후보 17개 중 14개가 기대대로 판정). 테스트는 가짜 응답을 쓴다: `python -m pytest tests/test_webhybrid.py -q` (74개)

