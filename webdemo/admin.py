"""Safety Controller 관리 도구. 서버를 돌리는 컴퓨터에서만 실행한다(웹에는 복구 기능을 열지 않는다).
  python -m webdemo.admin status
  python -m webdemo.admin recover              # 상태 점검(Azure 실제 호출) 통과 + '복구' 입력 시에만
  python -m webdemo.admin report <request_id>  # 사람이 확인한 중대한 위험 오류 기록(기준 1건이면 자동 중지)
관리자 인증은 '이 컴퓨터와 DB 파일에 접근할 수 있는 사람'으로 한정하는 수준이다. 서비스용 인증이 아니다."""
import json, sys
from webdemo import hybrid_engine as H


def health_check():
    """NLI 와 GPT 가 실제로 정상 응답하는지 한 번씩 확인한다. 판정 품질까지 보장하지는 않는다."""
    H.use_package()
    import hybrid_inference as hi
    claim = hi.corpus[7]["text"]                 # 근거 코퍼스의 문장 그대로
    try:
        hi.nli_predict(claim, [claim])
        hi.llm_predict(claim, [(7, 1.0)])
    except Exception as e:
        print("상태 점검 실패:", type(e).__name__)   # 예외 메시지는 주소가 섞일 수 있어 출력하지 않는다
        return False
    return True


def main(argv, ask=input, service=None, check=health_check):
    cmd = argv[0] if argv else "status"
    if cmd == "recover" and service is None and H.missing_env():
        print("Azure 환경변수가 없어 상태 점검을 할 수 없어요:", ", ".join(H.missing_env()))
        return 2
    service = service or H.load_service()
    if cmd == "status":
        print(json.dumps(service.monitoring_status(), ensure_ascii=False, indent=2))
        return 0
    if cmd == "recover":
        status = service.monitoring_status()
        if status["status"] != "BLOCKED":
            print("중지 상태가 아니에요:", status["status"])
            return 0
        print("중지 사유:", status["block_reason"])
        if ask("원인을 확인했으면 '복구'를 입력하세요: ").strip() != "복구":
            print("취소했어요.")
            return 1
        try:
            after = service.controller.recover(admin_authorized=True, health_check=check)
        except RuntimeError:
            print("상태 점검을 통과하지 못해 중지 상태를 유지해요.")
            return 1
        print("복구했어요:", after["status"])
        return 0
    if cmd == "report" and len(argv) == 2:
        if ask("사람이 확인한 중대한 위험 오류라면 '확인'을 입력하세요: ").strip() != "확인":
            print("취소했어요.")
            return 1
        try:
            service.controller.report_confirmed_dangerous_error(argv[1])
        except ValueError:
            print("그런 요청 번호가 없어요.")
            return 1
        print("기록했어요:", service.monitoring_status()["status"])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
