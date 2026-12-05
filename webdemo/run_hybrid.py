"""Azure 설정을 화면에 보이지 않게 입력받아, 시연 녹화 후 재생 모드 서버를 켠다.
  python -m webdemo.run_hybrid
입력값은 이 프로세스의 환경변수에만 두고 파일·로그에 남기지 않는다. 창을 닫으면 사라진다."""
import getpass, os, sys
from webdemo import admin
from webdemo import hybrid_engine as H

PORT = 8001
ASK = (("AZURE_NLI_ENDPOINT", "1/5 Azure ML 엔드포인트의 REST 주소 (https://...)"),
       ("AZURE_NLI_KEY", "2/5 Azure ML 엔드포인트의 기본 키"),
       ("AZURE_OPENAI_ENDPOINT", "3/5 Azure OpenAI 엔드포인트 (https://...)"),
       ("AZURE_OPENAI_KEY", "4/5 Azure OpenAI 키"),
       ("AZURE_OPENAI_DEPLOYMENT", "5/5 Azure OpenAI 배포 이름 (이 칸은 화면에 보여요)"))


def collect(env, hidden=getpass.getpass, shown=input, out=print):
    """비어 있는 항목만 묻는다. 잘못된 값은 되풀이해 묻되, 입력한 값은 다시 출력하지 않는다."""
    for name, label in ASK:
        while not env.get(name):
            ask = shown if name.endswith("DEPLOYMENT") else hidden
            value = ask(label + ": ").strip().strip("\"'")
            if not value or any(c.isspace() for c in value):
                out("  비어 있거나 공백이 섞였어요. 다시 넣어 주세요.")
            elif name.endswith("ENDPOINT") and not value.startswith("https://"):
                out("  https:// 로 시작하는 주소여야 해요. 키를 주소 칸에 넣지 않았는지 확인해 주세요.")
            else:
                env[name] = value
                out(f"  받았어요 ({len(value)}자)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("붙여넣어도 글자가 보이지 않는 게 정상이에요. 붙여넣고 Enter 를 누르세요. (그만두기: Ctrl+C)\n")
    collect(os.environ)
    os.environ["DEMO_ENGINE"] = "hybrid"
    os.environ.pop("DEMO_REPLAY", None)
    service = H.load_service()
    if service.monitoring_status()["status"] == "BLOCKED":
        if admin.main(["recover"], service=service) != 0 or service.monitoring_status()["status"] == "BLOCKED":
            return 1
    from webdemo import record
    sys.argv = [sys.argv[0]]
    cache = os.path.join(H.ROOT, "runtime", "demo_cache_hybrid.json")
    try:
        record.main()
    except RuntimeError as e:
        print("\n녹화 실패:", e)
        print("현재 상태:", service.monitoring_status()["status"], "- 값이 맞는지 확인하고 다시 실행해 주세요.")
        return 1
    os.environ["DEMO_REPLAY"] = cache
    import uvicorn
    from webdemo.app import app
    print(f"\n서버를 켜요: http://localhost:{PORT}  (끄기: Ctrl+C)")
    uvicorn.run(app, host="127.0.0.1", port=PORT)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
