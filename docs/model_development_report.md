# GLP-1 모델 개선 실험 (E00–E06)

## 실험 환경
- 기준 커밋: `e17f9b8`, 작업 브랜치: `feat/model-develop`.
- v7 주장 333건(근거 있음 131, 판단 불가 161, 모순 41), URL 204개, 근거 58개.
- URL 단위 GroupKFold 5-fold OOF, KLUE-RoBERTa-base NLI 초기 모델, 도메인 학습 5 epochs, batch 16, LR 2e-5, max length 192, 판정 임계값 0.5.
- 원래 실행 환경: PyTorch 2.14.1+cu130, Transformers 5.22.1, Colab GPU (노트북 로그 기준).

## 결과
| 실험 | Accuracy | Macro-F1 | 모순 Recall |
|---|---:|---:|---:|
| KLUE-NLI | .511 | .343 | .122 |
| Domain CE | .646 | .547 | .220 |
| WCE alpha=.5 | .640 | .559 | .293 |
| Focal alpha=0 gamma=1 | .661 | .565 | .244 |
| Pair top2 | .625 | .541 | .268 |
| Pair top1 | .556 | .468 | .195 |
| Pair gold first | .595 | .526 | .317 |

검색 Top-5 확장 시 Macro-F1 .541로 하락. 정답 근거가 있는 264건에서 검색 Top-3 .521, Oracle .496, Union .526. Oracle은 근거 문장의 충분성 및 판정 로직에 영향을 받는 진단 실험이며 순수 NLI 상한선은 아니다.

### Multi-seed (42,123,777,2026,3407)
| 모델 | Accuracy 평균±SD | Macro-F1 평균±SD | 모순 Recall 평균±SD |
|---|---|---|---|
| CE | .6529±.0110 | .5540±.0178 | .2244±.0362 |
| WCE .5 | .6396±.0047 | .5434±.0119 | .2293±.0408 |
| Focal 0/1 | .6505±.0110 | .5486±.0173 | .2146±.0318 |
| Focal .5/2 | .6390±.0219 | .5318±.0288 | .1902±.0401 |

4개 모델 × 5개 seed × 5 folds. 평균 성능에서 CE 우세. 손실함수 변경의 일관된 개선은 확인되지 않았다. Pair 감소 실험은 optimizer steps도 감소하여 효과가 혼재한다. 동일 데이터에서 반복 비교한 탐색적 결과이며 독립 테스트나 통계적 유의성은 확인하지 않았다. 기존 담당자의 최고 정확도 .676의 발생 조건도 별도 확인이 필요하다.

## 재현 및 복구
- 루트의 7개 `cv_*` / `ms_cv_*` 신규 스크립트는 원래 노트북의 코드 생성 셀을 실행해 복구했다. `experiments/model_develop/cv_domain_reference.py`는 노트북에 출력된 기존 baseline 코드의 참고 사본이다. 기존 루트 `cv_domain.py`는 덮어쓰지 않는다.
- 원래 baseline 코드와 `factcheck.py`, 데이터, requirements는 기준 커밋의 저장소에 있어야 한다. `out/klue_model`은 Drive 백업에서 복원한다. 모델 가중치는 Git에 올리지 않는다.
- 선택한 실험 실행 예시(저장소 루트): `python experiments/model_develop/run_sweeps.py multiseed`. 다른 stage: oracle, weighted, focal, pairs. 재학습이 필요한 경우에만 실행한다.
- `results/model_develop` CSV는 노트북의 저장된 출력에서 복원한 반올림 요약치이며 원본 OOF JSON이 아니다. Multi-seed 표에서 생략된 열은 복원하지 않았다. 그래프 PNG는 저장된 원래 출력이다.
- Drive에 보존된 `cv_pred.json`, `cv_oracle_pred.json`, `oracle_results.csv`는 별도로 복사할 수 있다. 나머지 개별 OOF 및 seed별 원시 수치는 현재 확인된 백업에 없다. 생성 코드 문법은 검증했으나 학습 재실행은 하지 않았다.
- `model_develop.ipynb`는 중복 셀 및 초기 탐색/복구 셀을 제거한 기록용 노트북이다. 저장된 출력은 과거 실행 결과이며 새 실행을 의미하지 않는다.
