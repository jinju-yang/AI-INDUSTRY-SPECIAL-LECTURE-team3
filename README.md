# GLP-1 게시글 사실 검증 — 모델 파트

파이프라인: 문장 분리 → 주장 선택(규칙) → 근거 검색(BM25 + 글자 n-gram, top-3) → 3분류(근거 있음 / 판단 불가 / 근거와 모순) → 임계값 판정 → Streamlit 화면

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
