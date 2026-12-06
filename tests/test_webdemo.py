"""웹 시연 단위 테스트 (모델·네트워크 없이 CPU 에서). 실행: python -m pytest tests/test_webdemo.py -q
- 임계값 판정, 네이버 URL 변환, SSRF 차단, 본문 추출/실패 처리, API 스키마·오류, 해설 문구
"""
import os, socket, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from webdemo import fetch
from webdemo.fetch import FetchError, check_url, naver_mobile_url, fetch_article, extract_naver, extract_generic, ERR_BODY
from webdemo.why import make_why, bound_diff, number_diff
from verify_pipeline import decide_thresholds


# ---------- 임계값 판정 ----------
def test_decide_thresholds_neutral_when_both_below():
    assert decide_thresholds(0.4, 0.3, 0.5, 0.5) == "판단 불가"
    assert decide_thresholds(0.5, 0.1, 0.5, 0.5) == "근거 있음"          # 임계값과 같으면 통과
    assert decide_thresholds(0.7, 0.8, 0.5, 0.5) == "근거와 모순"        # 둘 다 넘으면 큰 쪽
    assert decide_thresholds(0.9, 0.8, 0.5, 0.5) == "근거 있음"
    assert decide_thresholds(0.9, 0.8, 0.95, 0.95) == "판단 불가"        # 임계값을 올리면 판단 불가로


# ---------- 네이버 URL ----------
@pytest.mark.parametrize("u,want", [
    ("https://blog.naver.com/abc_12/223456789012", "https://m.blog.naver.com/PostView.naver?blogId=abc_12&logNo=223456789012"),
    ("https://m.blog.naver.com/abc_12/223456789012", "https://m.blog.naver.com/PostView.naver?blogId=abc_12&logNo=223456789012"),
    ("https://blog.naver.com/PostView.naver?blogId=hurururice3&logNo=224481684556", "https://m.blog.naver.com/PostView.naver?blogId=hurururice3&logNo=224481684556"),
    ("https://m.blog.naver.com/PostView.naver?blogId=hurururice3&logNo=224481684556&proxyReferer=x", "https://m.blog.naver.com/PostView.naver?blogId=hurururice3&logNo=224481684556"),
    ("https://example.com/abc/123", None),
    ("https://blog.naver.com/abc", None),
    ("https://evil.com/?u=https://blog.naver.com/a/1", None),
])
def test_naver_mobile_url(u, want):
    assert naver_mobile_url(u) == want


# ---------- SSRF ----------
@pytest.fixture
def dns(monkeypatch):
    table = {}
    def fake(host, port, *a, **k):
        if host in table:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in table[host]]
        return real(host, port, *a, **k)
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return table


@pytest.mark.parametrize("u", [
    "ftp://example.com/a", "file:///etc/passwd", "javascript:alert(1)", "gopher://example.com", "//example.com/a", "example.com",
    "http://localhost/a", "http://foo.localhost/a", "http://127.0.0.1/a", "http://127.1/a", "http://0.0.0.0/a", "http://10.0.0.5/a",
    "http://192.168.0.1/a", "http://172.16.3.4/a", "http://169.254.169.254/latest/meta-data", "http://[::1]/a",
    "http://2130706433/a", "http://0x7f000001/a", "http://[::ffff:127.0.0.1]/a", "http://100.64.0.1/a",
    "http://example.com:8080/a", "http://user:pw@example.com/a",
])
def test_ssrf_blocked(u):
    with pytest.raises(FetchError):
        check_url(u)


def test_ssrf_dns_to_private_blocked_and_public_allowed(dns):
    dns["evil.example"] = ["10.1.2.3"]
    dns["mixed.example"] = ["93.184.216.34", "127.0.0.1"]
    dns["ok.example"] = ["93.184.216.34"]
    for h in ("evil.example", "mixed.example"):
        with pytest.raises(FetchError):
            check_url(f"https://{h}/a")
    assert check_url("https://ok.example/a") == "https://ok.example/a"


def test_redirect_to_private_blocked(dns, monkeypatch):
    dns["ok.example"] = ["93.184.216.34"]

    class R:
        is_redirect, status_code, headers, encoding, apparent_encoding = True, 302, {"Location": "http://169.254.169.254/x"}, "utf-8", "utf-8"
        def close(self): pass
    class S:
        calls = []
        def get(self, url, **k):
            S.calls.append(url)
            return R()
    with pytest.raises(FetchError):
        fetch._get("https://ok.example/start", session=S())
    assert S.calls == ["https://ok.example/start"]          # 사설 주소로는 요청이 나가지 않았다


def test_response_size_limit(dns):
    dns["ok.example"] = ["93.184.216.34"]

    class R:
        is_redirect, status_code, headers, encoding, apparent_encoding = False, 200, {}, "utf-8", "utf-8"
        def iter_content(self, n):
            for _ in range(40):
                yield b"a" * 100000
        def close(self): pass
    class S:
        def get(self, *a, **k): return R()
    with pytest.raises(FetchError, match="너무 커서"):
        fetch._get("https://ok.example/big", session=S())


# ---------- 본문 추출 ----------
NEW = """<html><head><meta property="og:title" content="마운자로 후기 : 네이버 블로그"></head><body>
<div class="se-main-container"><div class="se-component"><p class="se-text-paragraph">마운자로는 주 1회 맞는 주사예요.</p></div>
<div class="se-component"><p class="se-text-paragraph">처음에는 2.5mg으로 시작합니다.</p><script>var x=1</script></div></div><div>광고</div></body></html>"""
OLD = '<html><body><div id="postViewArea"><p>구형 에디터 본문입니다. 위고비는 전문의약품이에요.</p></div></body></html>'


def test_extract_naver_new_and_old():
    t, title = extract_naver(NEW)
    assert "주 1회" in t and "2.5mg" in t and "광고" not in t and "var x" not in t
    assert title.startswith("마운자로 후기")
    t2, _ = extract_naver(OLD)
    assert "구형 에디터 본문" in t2
    assert extract_naver("<html><body><div>없음</div></body></html>") == ("", "")


def test_fetch_article_naver_uses_mobile_url(dns):
    dns["blog.naver.com"] = ["223.130.200.104"]
    got = []
    def getter(u):
        got.append(u)
        return NEW, u
    title, text = fetch_article("https://blog.naver.com/abc/223456789012", getter=getter)
    assert got == ["https://m.blog.naver.com/PostView.naver?blogId=abc&logNo=223456789012"]
    assert title == "마운자로 후기" and "2.5mg" in text


def test_fetch_failure_messages(dns):
    dns["blog.naver.com"] = ["223.130.200.104"]
    dns["ok.example"] = ["93.184.216.34"]
    with pytest.raises(FetchError, match="본문을 가져오지 못했어요"):
        fetch_article("https://blog.naver.com/abc/223456789012", getter=lambda u: ("<html><body>삭제된 글</body></html>", u))
    with pytest.raises(FetchError, match="직접 붙여넣어"):
        fetch_article("https://ok.example/x", getter=lambda u: ("<html><body></body></html>", u))
    assert ERR_BODY == "본문을 가져오지 못했어요. 글을 직접 붙여넣어 주세요"


def test_extract_generic_fallback():
    html = "<html><head><title>제목</title></head><body><nav>메뉴</nav><article><p>" + "마운자로는 전문의약품이라 의사 처방이 필요합니다. " * 3 + "</p></article></body></html>"
    t, title = extract_generic(html)
    assert "전문의약품" in t and title == "제목"


# ---------- 해설 문구 ----------
EV = [{"n": "근거4", "s": "[근거4] 식약처 - 안전사용", "t": "체중이 60kg을 초과하는 비만 환자에 한해 처방 가능하며 2.5 mg으로 시작한다."}]


def test_why_boundary_and_numbers():
    assert bound_diff("체중 60kg 이상", EV[0]["t"]) == ("60kg 이상", "60kg 초과")
    assert "기준이 달라요" in make_why("con", "체중 60kg 이상이면 맞을 수 있어요.", EV, 0.9)
    w = make_why("con", "시작 용량은 5mg 입니다.", EV, 0.9)
    assert "'5mg'" in w and "2.5mg" in w
    assert "일치" in make_why("ent", "아무 문장 3회", EV, 0.95) and "다만" not in make_why("ent", "아무 문장 3회", EV, 0.95)
    assert "확인하거나 반박할 수 없어요" in make_why("neu", "다른 주장", EV, 0.9)
    assert "확신도가 낮" in make_why("con", "시작 용량은 5mg 입니다.", EV, 0.55)
    assert number_diff("1주 1회", ["2주 마다"]) is not None


# ---------- API ----------
class FakeEngine:
    def verify_text(self, text, threshold=None, max_claims=12):
        return text, [{"id": "c1", "text": "주장", "v": "neu", "conf": 0.9, "why": "x", "ev": [{"n": "근거1", "s": "s", "t": "t"}]}], 1


@pytest.fixture
def client(dns):
    from fastapi.testclient import TestClient
    from webdemo.app import app
    app.state.engine_factory = FakeEngine
    dns["blog.naver.com"] = ["223.130.200.104"]
    with TestClient(app) as c:
        yield c


def test_api_input_validation(client):
    assert client.post("/api/verify", json={}).status_code == 400
    assert client.post("/api/verify", json={"text": "가나다라마바사아자차", "url": "https://a.com"}).status_code == 400
    assert client.post("/api/verify", json={"text": "짧아"}).status_code == 400
    assert client.post("/api/verify", json={"text": "가나다라마바사아자차", "threshold": 0.1}).status_code == 422


def test_api_text_ok_schema(client):
    r = client.post("/api/verify", json={"text": "마운자로는 주 1회 맞는 주사예요."})
    d = r.json()
    assert r.status_code == 200 and d["source"] == "text" and d["claims"][0]["v"] in ("ent", "neu", "con")
    assert {"title", "claims", "source", "text"} <= set(d) and {"id", "text", "v", "conf", "why", "ev"} <= set(d["claims"][0])


def test_api_url_blocked_and_failure(client, monkeypatch):
    r = client.post("/api/verify", json={"url": "http://127.0.0.1/secret"})
    assert r.status_code == 422 and "내부 주소" in r.json()["error"]
    assert client.post("/api/verify", json={"url": "http://127.0.0.1:8000/secret"}).status_code == 422
    monkeypatch.setattr("webdemo.app.fetch_article", lambda u: (_ for _ in ()).throw(FetchError(ERR_BODY)))
    r = client.post("/api/verify", json={"url": "https://blog.naver.com/abc/223456789012"})
    assert r.status_code == 422 and r.json()["error"] == ERR_BODY


def test_api_model_missing_gives_guidance():
    from fastapi.testclient import TestClient
    from webdemo.app import app
    def boom():
        raise FileNotFoundError("모델 폴더가 없어요: models/final_model")
    app.state.engine_factory = boom
    with TestClient(app) as c:
        assert c.get("/api/health").json()["ok"] is False
        r = c.post("/api/verify", json={"text": "마운자로는 주 1회 맞는 주사예요."})
        assert r.status_code == 503 and "모델 폴더가 없어요" in r.json()["error"]
        assert c.get("/").status_code == 200            # 화면은 모델 없이도 뜬다


# ---------- 줄바꿈 문장 나누기 ----------
def test_split_lines_separates_items():
    from webdemo.split import extract_claims_by_line
    got = extract_claims_by_line("체중 기준: 60kg 이상\n냉장 보관이 어려운 경우 30℃ 이하에서 21일 이내 사용할 수 있어요")
    assert got == ["체중 기준: 60kg 이상", "냉장 보관이 어려운 경우 30℃ 이하에서 21일 이내 사용할 수 있어요"]


@pytest.mark.parametrize("text", [
    "일반적인 성인 시작 용량은\n2.5mg을 주 1회 사용해요.",                 # 조사로 끝남
    "식욕을 줄이고 체중 감량에 도움을 주는\n약이라 부작용도 확인해야 해요.",     # 관형형
    "체중이 60kg을 넘고\n전문의 상담을 받은 청소년만 처방돼요.",                 # 연결어미
    "처방 적합성, 비용, 추적 진료를\n함께 확인해야 해요.",                       # 목적격 조사
    "임신 중에는 의사의 안내에 따를 수\n있도록 미리 알려야 해요.",               # 의존명사 '수'
])
def test_split_lines_joins_wrapped_sentence(text):
    from webdemo.split import extract_claims_by_line
    got = extract_claims_by_line(text)
    assert got == [text.replace("\n", " ")]


@pytest.mark.parametrize("text", [          # 실제 블로그: 화면 폭에 맞춰 명사에서도 줄을 바꾼 문장은 하나로 이어야 한다
    "오심·구토·설사로 인한\n탈수는 심하면 급성 신장\n손상을 유발할 수 있어\n고령자에서 특히 고려됩니다.",
    "허가사항에는 만 18세 미만\n소아 환자에서 안전성과\n유효성이 확립되지\n않았다고 적혀 있습니다.",
    "임신을 계획하는 경우\n약물의 체내 잔류기간을 고려해 사전 중단 및 피임 기간\n(제품에 따라 중단 후 최소 1~2개월)을 준수해야 합니다.",
])
def test_split_lines_keeps_hard_wrapped_paragraph(text):
    from webdemo.split import extract_claims_by_line
    assert extract_claims_by_line(text) == [text.replace("\n", " ")]


def test_split_lines_bullets_blank_lines_and_headings():
    from webdemo.split import extract_claims_by_line, split_blocks
    text = "마운자로 부작용\n· 구토와 설사가 흔한 부작용이에요\n· 저혈당 위험이 있어요\n\n보관 방법\n2~8℃ 냉장 보관이 원칙이에요"
    got = extract_claims_by_line(text)
    assert got == ["· 구토와 설사가 흔한 부작용이에요", "· 저혈당 위험이 있어요", "2~8℃ 냉장 보관이 원칙이에요"]   # 소제목은 제외
    assert split_blocks("가격은 병원마다 달라요\n\n주 1회 맞아요") == ["가격은 병원마다 달라요", "주 1회 맞아요"]


def test_engine_splits_newline_claims():
    from webdemo.engine import Engine
    eng = Engine(scorer=FakeScorer())
    _, claims, _ = eng.verify_text("체중 기준: 60kg 이상\n냉장 보관은 2~8℃가 원칙이에요.")
    assert [c["text"] for c in claims] == ["체중 기준: 60kg 이상", "냉장 보관은 2~8℃가 원칙이에요."]


# ---------- 엔진: 모순은 검색 1순위 근거에서만 ----------
class RowsScorer:
    def __init__(self, rows):
        self.rows = np.array(rows)

    def proba_batch(self, premises, claim):
        return self.rows[: len(premises)]


def test_contradiction_only_from_top_evidence():
    from webdemo.engine import Engine
    claim = "개인의 건강 상태와 부작용, 경제적인 부담까지 종합적으로 고려해야 합니다."
    # 1순위 근거는 근거 있음 0.84, 관련 없는 3순위 근거가 모순 0.98 -> 모순이 아니라 근거 있음
    eng = Engine(scorer=RowsScorer([[0.84, 0.16, 0.003], [0.2, 0.79, 0.003], [0.016, 0.004, 0.98]]))
    r = eng.verify_claim(claim)
    assert r["v"] == "ent" and r["ev"][0]["n"] == eng.evidence_item(eng.retriever.search(claim, 3)[0][0])["n"]
    # 1순위 근거가 모순이면 그대로 모순
    eng = Engine(scorer=RowsScorer([[0.02, 0.05, 0.93], [0.3, 0.6, 0.1], [0.3, 0.6, 0.1]]))
    assert eng.verify_claim(claim)["v"] == "con"
    # 1순위가 판단 불가이고 3순위만 모순이어도 판단 불가
    eng = Engine(scorer=RowsScorer([[0.1, 0.85, 0.05], [0.2, 0.7, 0.1], [0.01, 0.01, 0.98]]))
    assert eng.verify_claim(claim)["v"] == "neu"


# ---------- 엔진: 주장 12개 제한 ----------
class FakeScorer:
    def proba_batch(self, premises, claim):
        return np.array([[0.2, 0.7, 0.1]] * len(premises))


def test_engine_caps_claims_and_dedups():
    from webdemo.engine import Engine
    eng = Engine(scorer=FakeScorer())
    text = " ".join(f"마운자로는 {i}주 동안 {i}mg을 투여하는 약이에요." for i in range(1, 21)) + " 마운자로는 1주 동안 1mg을 투여하는 약이에요."
    norm, claims, n_all = eng.verify_text(text)
    assert len(claims) == 12 and n_all == 20 and [c["id"] for c in claims][:2] == ["c1", "c2"]
    assert all(len(c["ev"]) == 3 and c["v"] == "neu" for c in claims)
    assert claims[0]["ev"][0]["n"].startswith("근거") and "[근거" not in claims[0]["ev"][0]["s"]
    _, q, _ = eng.verify_text("1. 위고비와 마운자로, 무엇이 다를까? 마운자로는 2.5mg으로 시작하는 약이에요.")
    assert [c["text"] for c in q] == ["마운자로는 2.5mg으로 시작하는 약이에요."]       # 질문형 소제목은 주장에서 제외
    _, c2, _ = eng.verify_text(text, threshold=0.5)          # 판단 불가 확률이 0.7 이어도 ent/con 둘 다 0.5 미만이면 판단 불가
    assert all(c["v"] == "neu" for c in c2)
