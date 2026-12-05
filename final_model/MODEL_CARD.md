# Model Card — Hybrid C P01

## 1. Model Details

- Model: Hybrid_C_P01
- NLI Model: glp1-hybrid-c-nli:1
- Base Architecture: KLUE-RoBERTa
- Deployment: Azure Machine Learning
- Region: Korea Central
- LLM: Azure OpenAI GPT-4.1-mini
- Task: Evidence-based Medical Fact Verification
- Language: Korean
- Version: 1.0

## 2. Intended Use

GLP-1 관련 온라인 게시글의 주장을 제공된 근거 문장과
비교하여 다음 세 가지 클래스로 판정하는 모델이다.

- 근거 있음 (Entailment)
- 판단 불가 (Neutral)
- 근거와 모순 (Contradiction)

본 모델은 학부 연구 프로젝트를 목적으로 개발되었으며,
의료 정보의 사실검증을 보조하는 용도로 사용한다.

의료 진단, 처방, 복약 지도 및 임상 의사결정을
직접 수행하는 용도로 설계되지 않았다.

## 3. Training Data

| 항목 | 수량 |
|---|---:|
| 전체 검토 주장 | 333 |
| 근거 있음 | 124 |
| 판단 불가 | 175 |
| 근거와 모순 | 34 |
| 근거 코퍼스 | 58 |
| 실제 최종 학습 대상 주장 | 332 |
| 최종 NLI 학습 쌍 | 729 |

라벨 검토를 통해 기존 데이터의 판정 불일치 및
근거와 주장 사이의 관계를 재검토하였다.

최종 모델 학습에는 합성 데이터를 사용하지 않았다.

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 5 |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Maximum Sequence Length | 192 |
| Random Seed | 42 |
| Loss Function | Cross Entropy |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.1 |

## 5. Hybrid Architecture

### 5.1 NLI Retrieval

- BM25 Weight: 0.8
- Character TF-IDF Weight: 0.2
- Top-K: 3
- Normalization: Min-Max

### 5.2 NLI Decision

- Aggregation: Max-All
- Entailment Threshold: 0.30
- Contradiction Threshold: 0.65

각 근거 문장에 대한 NLI 확률을 계산한 후,
클래스별 최대 점수와 임계값을 이용하여 판정한다.

### 5.3 Selective LLM Routing

다음 두 조건을 모두 만족하는 경우 LLM 재검증을 수행한다.

1. NLI의 초기 판정이 근거 있음인 경우
2. 주장에 수치, 조건, 부정 표현 중 하나 이상 포함된 경우

LLM 검색은 BM25 0.5 및 Character TF-IDF 0.5를
사용하여 상위 3개 근거를 검색한다.

- LLM: GPT-4.1-mini
- Prompt: P01
- Temperature: 0
- Max Tokens: 150

LLM이 판단 불가 또는 근거와 모순으로 판정하면
기존 NLI의 지지 판정을 하향 조정한다.

## 6. Model Evaluation

글 단위 URL 그룹을 기준으로 5-fold GroupKFold를
수행하여 OOF 예측 결과를 평가하였다.

| Metric | Optimized NLI | Hybrid C |
|---|---:|---:|
| Accuracy | 0.6967 | 0.7147 |
| Macro-F1 | 0.6000 | 0.6060 |
| Entailment Precision | 0.6691 | 0.8182 |
| Entailment Recall | 0.7500 | 0.5806 |
| Contradiction Precision | 0.4167 | 0.3667 |
| Contradiction Recall | 0.2941 | 0.3235 |
| False Support | 46 | 16 |
| Dangerous Error | 8 | 5 |

### Risk-related Metrics

False Support:
실제 라벨이 판단 불가 또는 근거와 모순이지만
모델이 근거 있음으로 판정한 경우.

Dangerous Error:
실제 라벨이 근거와 모순이지만
모델이 근거 있음으로 판정한 경우.

### Main Results

- False Support 감소율: 65.2%
- Dangerous Error 감소율: 37.5%
- 선택적 LLM 호출 대상: 103/333
- 선택적 LLM 호출 비율: 30.93%

상기 호출 비율은 기존 OOF 예측을 기반으로
산출한 실험 결과이며 실제 운영 호출 비율은 달라질 수 있다.

## 7. Model Selection

실험에서 가장 높은 Macro-F1을 기록한 모델은
Hybrid A로, Macro-F1은 0.6167이었다.

그러나 의료 정보 사실검증의 특성을 고려하여
단순한 평균 분류 성능보다 잘못된 지지 판정의
감소를 우선적인 모델 선정 기준으로 적용하였다.

Hybrid C는 Optimized NLI 대비 False Support를
46건에서 16건으로 감소시켰다.

다만 지지 판정 Precision이 증가하는 대신
Recall이 감소하는 Trade-off가 존재한다.

따라서 Hybrid C는 모든 성능 지표에서 우수한 모델이
아니라 위험 판정 감소를 우선한 모델이다.

## 8. Deployment Validation

| 검증 항목 | 결과 |
|---|---|
| Azure ML Online Endpoint 배포 | PASS |
| Azure REST API 호출 | HTTP 200 |
| 로컬 및 Azure 확률 출력 비교 | PASS |
| 테스트 입력 최대 절대 오차 | 0.0 |
| 기존 Retrieval 재현성 | 333/333 |
| 최적화 Retrieval 재현성 | 333/333 |
| NLI 판정 규칙 재현성 | 333/333 |
| Routing 대상 ID 재현성 | 103/103 |
| 독립 Python 모듈 Import | PASS |
| 독립 패키지 실제 API 통합 추론 | PASS |

### Single-request Latency

| Test | Latency |
|---|---:|
| Azure NLI API | 0.6477 sec |
| Hybrid Inference | 2.8693 sec |
| Monitored Package Inference | 3.4183 sec |

상기 응답 시간은 개별 테스트 요청의 측정값이다.
평균 응답 시간이나 부하 테스트 결과를 의미하지 않는다.

## 9. Responsible AI

### 9.1 Reliability and Safety

- NLI 응답 확률의 형태 및 범위 검사
- NaN 및 무한대 값 검사
- 근거별 확률 합계 검사
- LLM 응답 형식 및 근거 번호 검사
- 필수 LLM 재검증 실패 시 자동 판정 유보
- 추론 오류율 및 연속 실패 감시
- 임계값 초과 시 자동 추론 중지
- Azure Monitor 응답 지연 경고 규칙 생성

### 9.2 Accountability

- 요청별 UUID 생성
- SQLite 기반 추론 및 운영 이벤트 기록
- 자동 중지 사유 기록
- 중지 상태 영구 저장
- 관리자 승인 기반 복구 인터페이스
- Health Check 실패 시 복구 차단
- 복구 전후 운영 이력 분리 및 보존

### 9.3 Transparency

- 최종 판정 결과 제공
- NLI 및 LLM 개별 판정 제공
- 최종 판정 주체 제공
- 검색 근거 및 출처 제공
- LLM 판정 이유 제공
- 모델 성능 및 한계 문서화

선택된 근거와 LLM의 판정 이유는 모델 출력이며,
판정 정확성이나 설명의 충실성을 보장하지 않는다.

### 9.4 Privacy and Security

- API Key 환경변수 관리
- 실제 인증 정보 GitHub 업로드 제외
- 자체 감사 로그에 의료 정보 원문 미저장
- 예외 메시지 내 인증 정보 미저장
- 운영 데이터베이스 외부 공개 제한

개인정보 미저장 검증은 자체 SQLite 감사 로그에
한정하며 외부 API 및 웹 서버 로그 전체를 의미하지 않는다.

### 9.5 Fairness

클래스별 Precision, Recall, F1 및 오류 분포를
분석하여 특정 판정 유형의 성능 저하를 검토하였다.

다만 인구집단별 공정성 및 인구통계학적 편향은
별도로 평가하지 않았다.

### 9.6 Inclusiveness

비전문가가 이해할 수 있도록 한국어 판정 결과와
근거 정보를 제공하도록 설계하였다.

실제 사용자 이해도 및 접근성은 별도로 검증하지 않았다.

## 10. Safety Monitoring Policy

| Monitoring Metric | Threshold | Action |
|---|---|---|
| 추론 실패율 | 5% 이상 | 경고 |
| 추론 실패율 | 10% 이상 | 자동 중지 |
| 연속 추론 실패 | 3회 | 자동 중지 |
| NLI-LLM 불일치율 | 50% 이상 | 경고 |
| 확인된 중대한 위험 오류 | 1건 | 자동 중지 |
| 필수 LLM 재검증 실패 | 1건 | 개별 판정 유보 |
| 비정상 NLI 확률 응답 | 1건 | 개별 응답 차단 |

최근 100건의 추론 요청을 대상으로 감시한다.
실패율 평가는 최소 20건부터 수행한다.

불일치율 경고는 유효한 LLM 재검증 응답이
최소 20건 이상 확보된 경우 적용한다.

상기 임계값은 초기 운영 정책으로 제안된 값이며
실험적으로 최적화된 임계값은 아니다.

## 11. Responsible AI Functional Tests

| Test | Result |
|---|---|
| 정상 추론 요청 처리 | PASS |
| 연속 실패 3회 자동 중지 | PASS |
| 중지 이후 신규 모델 호출 차단 | PASS |
| Controller 재생성 후 중지 상태 유지 | PASS |
| 비인가 복구 차단 | PASS |
| Health Check 실패 시 복구 차단 | PASS |
| 관리자 승인 후 복구 | PASS |
| 복구 이후 정상 추론 | PASS |
| 오류율 기반 경고 | PASS |
| 오류율 기반 자동 중지 | PASS |
| NLI-LLM 불일치율 경고 | PASS |
| 필수 LLM 재검증 실패 시 판정 유보 | PASS |
| 비정상 확률 응답 차단 | PASS |
| 확인된 위험 오류에 따른 자동 중지 | PASS |
| 중복 위험 오류 기록 방지 | PASS |
| 의료 정보 원문 로그 미저장 | PASS |
| 인증 정보 로그 미저장 | PASS |

Total: 17/17 functional checks passed.

위 검증은 Mock API 및 SQLite를 활용한 기능 테스트다.
실제 상용 의료 서비스의 안전성을 입증하지 않는다.

## 12. Human Oversight

운영 중지 상태에서는 신규 자동 판정 요청을 차단한다.

운영 복구는 관리자 승인 및 Health Check를
통과한 경우에만 수행하도록 설계하였다.

현재 구현은 관리자 인증과 연결하기 위한 인터페이스다.
실제 관리자 인증 및 Health Check 구현은
웹 서비스 연동 단계에서 적용해야 한다.

일반 사용자가 관리자 복구 및 위험 오류 확인 기능을
직접 실행하지 못하도록 접근 권한을 제한해야 한다.

## 13. Known Limitations

- 소규모 데이터셋 및 클래스 불균형
- 제한적인 근거 코퍼스
- 검색 과정에서 서로 다른 약물의 근거 혼입 가능성
- 수치 및 조건 표현에 대한 추론 오류
- LLM의 근거 누락 및 잘못된 근거 해석 가능성
- 반복적인 OOF 기반 모델 선정으로 인한 평가 편향 가능성
- 독립적인 외부 테스트 데이터 평가 미수행
- 확률 점수에 대한 별도의 Calibration 미수행
- 실제 운영 데이터 기반 임계값 최적화 미수행
- 단일 프로세스 기반 Safety Controller
- 다중 프로세스 운영을 위한 추가 동시성 제어 필요
- 실제 관리자 인증 및 Health Check 연동 필요
- Azure 경고 규칙의 실제 이메일 수신 검증 필요
- 상용 의료 서비스 수준의 안전성 미입증

## 14. Evaluation and Operational Policy

기존 OOF 연구 평가에서는 LLM 재검증 실패 시
NLI 판정을 유지하는 Fallback 정책을 사용하였다.

최종 운영 Safe Mode에서는 필수 LLM 재검증에
실패하면 기존 판정을 유지하지 않고 판정을 유보한다.

따라서 기존 OOF Macro-F1 0.6060은
새로운 운영 안전 정책의 독립적인 성능 평가 결과가 아니다.

또한 과거 P01 실험과 현재 Azure OpenAI 실행 환경이
완전히 동일하다는 것은 입증되지 않았다.

최종 배포 모델의 기능 검증과 기존 OOF 성능 평가,
Responsible AI 안전관리 기능 검증은 구분하여 해석한다.

## 15. Service Integration

웹 서비스에서는 FactCheckService.verify()를 통해
사용자 추론 요청을 처리해야 한다.

NLI Endpoint를 직접 호출하거나 hybrid_verify()를
직접 사용하면 Safety Controller를 우회할 수 있다.

API Key는 서버 측에서만 관리하고,
운영 DB는 지속 가능한 저장소에 위치시켜야 한다.

판정 유보 및 운영 중지 상태를 일반적인
판단 불가 클래스와 구분하여 표시해야 한다.

본 시스템은 연구용 프로토타입이며,
의료 전문가의 판단을 대체하지 않는다.
