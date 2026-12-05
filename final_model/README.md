# GLP-1 Fact Verification — Hybrid C

## 1. Overview

GLP-1 관련 온라인 의료 정보를 제공된 근거 문장과
비교하여 사실 여부를 판정하는 Hybrid AI 모델이다.

- NLI: Azure ML Fine-tuned KLUE-RoBERTa
- Retrieval: BM25 + Character TF-IDF
- LLM: Azure OpenAI GPT-4.1-mini
- Responsible AI: Safety Controller 및 Audit Log

## 2. Environment

검증 환경: Python 3.13

    pip install -r requirements.txt

GPU, PyTorch 및 로컬 모델 가중치는 필요하지 않다.

## 3. Credentials

다음 환경변수를 설정한 후 모듈을 import한다.

- AZURE_NLI_ENDPOINT
- AZURE_NLI_KEY
- AZURE_OPENAI_ENDPOINT
- AZURE_OPENAI_KEY
- AZURE_OPENAI_DEPLOYMENT

.env.example을 참고한다.

실제 API Key는 GitHub에 업로드하지 않는다.
인증 정보는 서버 측에서만 관리한다.
.env 파일은 자동으로 로딩되지 않는다.

## 4. Usage

    from service import FactCheckService

    service = FactCheckService(
        db_path="safety.db"
    )

    result = service.verify(
        "마운자로는 주 1회 투여하는 약물이다."
    )

    print(result)

패키지 폴더를 Python 모듈 검색 경로에 포함해야 한다.

서비스에서는 동일한 service 인스턴스와
지속 가능한 DB 경로를 사용한다.

## 5. Response Schema

- final_label: 근거 있음 / 판단 불가 / 근거와 모순 / null
- status: completed / deferred / blocked
- nli_label: 1차 NLI 판정
- llm_label: LLM 재검증 판정
- llm_called: LLM 재검증 여부
- decision_source: 최종 판정 주체
- evidence: 선택된 근거 및 출처
- reason: LLM 판정 이유
- nli_scores: 클래스별 최대 NLI 점수
- request_id: 요청 식별자
- latency_sec: 추론 소요 시간
- safety: 운영 안전관리 상태

deferred 또는 blocked 상태에서는 final_label이 null이다.
이를 판단 불가와 동일하게 처리하지 않는다.

nli_scores는 클래스별 최대 점수이므로 합이 1이
될 필요가 없으며, 보정된 신뢰도 확률이 아니다.

evidence는 모델이 선택한 근거이며
최종 판정의 정확성을 보장하지 않는다.

일부 필드는 오류 및 차단 상태에서 생략될 수 있다.

## 6. Monitoring

    status = service.monitoring_status()
    print(status)

운영 상태:

- NORMAL: 정상 운영
- WARNING: 품질 또는 장애 경고
- BLOCKED: 자동 판정 중지

Safety Controller는 최근 100건의 추론 요청을 감시한다.
오류율 평가는 최소 20건부터 수행한다.

- 오류율 5% 이상: 경고
- 오류율 10% 이상: 자동 중지
- 연속 실패 3회: 자동 중지
- 유효한 LLM 재검증 20건 이상에서
  불일치율 50% 이상: 경고
- 관리자가 확인한 중대한 위험 오류 1건: 자동 중지

상기 임계값은 초기 운영 정책이며,
실험으로 최적화된 값은 아니다.

## 7. Administrator Integration

관리자가 확인한 위험 오류 기록:

    service.controller.report_confirmed_dangerous_error(
        request_id
    )

운영 복구 인터페이스:

    service.controller.recover(
        admin_authorized=authenticated_admin,
        health_check=verified_health_check
    )

authenticated_admin과 verified_health_check는
웹 서버에서 구현해야 하는 인증 및 정상 동작 검증이다.

일반 사용자에게 관리자 인터페이스를 노출하지 않는다.
관리자 인증 없이 임의로 True를 전달하여 복구하지 않는다.

위험 오류 보고 기능 역시 인증된 관리자만 호출하도록 한다.

## 8. Integration Requirements

- 사용자 추론은 service.verify()를 통해 수행한다.
- NLI Endpoint 직접 호출은 안전관리 기능을 우회한다.
- SQLite DB는 지속 가능한 서버 저장소에 위치시킨다.
- API Key 및 DB는 브라우저에 노출하지 않는다.
- 현재 Controller는 단일 프로세스 프로토타입이다.
- 다중 프로세스 운영에는 추가 동시성 제어가 필요하다.
- 실제 관리자 인증과 Health Check 연동은 별도로 필요하다.

## 9. Configuration

deployment_config.json:
최종 연구 및 배포 설정을 기록한 파일이다.
현재 추론 가중치와 임계값은 Python 코드에 정의되어 있다.

safety_config.json:
Safety Controller에서 실제로 사용하는 운영 정책 파일이다.

## 10. Validation

- Azure NLI REST API 검증: PASS
- Retrieval 재현성: 333/333
- NLI 집계 규칙 재현성: 333/333
- Routing 대상 ID 재현성: 103/103
- Responsible AI 기능 검증: 17/17
- 독립 패키지 실제 API 통합 검증: PASS
- Azure 응답 지연 경고 규칙 생성 완료

Responsible AI 기능 검증은 Mock 기반 테스트이며
실제 상용 서비스의 안전성을 입증하지는 않는다.

## 11. Limitations

본 시스템은 학부 연구 프로젝트의 프로토타입이다.

의료 정보의 사실검증을 보조하며,
의료 전문가의 판단이나 진단을 대체하지 않는다.

판단 불가는 제공된 근거만으로 확인할 수 없다는 뜻이다.
실제 사실 여부와 동일하지 않을 수 있다.

상세 성능 및 윤리적 고려사항은 MODEL_CARD.md를 참고한다.
