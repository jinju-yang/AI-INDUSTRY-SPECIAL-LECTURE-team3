"""Hybrid C 연동 테스트. Azure 를 부르지 않는다(팀원 모듈의 nli_predict/llm_predict 만 가짜, 안전장치와 DB 는 실제).
실행: python -m pytest tests/test_webhybrid.py -q"""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from fastapi.testclient import TestClient
from webdemo import admin, record, replay
from webdemo import app as webapp
from webdemo import hybrid_engine as H

SIMPLE = "마운자로를 맞으면 살이 빠지는 효과가 있어요."
NUMBER = "마운자로의 최대 용량은 주 1회 15mg이에요."


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """가짜 Azure 응답. state 를 바꿔 상황을 만든다."""
    H.use_package()
    import requests
    import hybrid_inference as hi
    state = {"probs": [0.1, 0.8, 0.1], "llm": None, "llm_error": None, "calls": 0}

    def nli(claim, premises):
        state["calls"] += 1
        return {"probabilities": np.tile(state["probs"], (len(premises), 1)), "latency_sec": 0.0, "http_status": 200}

    def llm(claim, retrieved):
        if state["llm_error"]:
            raise state["llm_error"]
        label = state["llm"]
        return {"label": label, "evidence": None if label == "판단 불가" else retrieved[-1][0] + 1, "reason": "가짜 이유"}

    def no_network(*a, **k):
        raise AssertionError("테스트에서 네트워크를 쓰면 안 돼요")

    monkeypatch.setattr(hi, "nli_predict", nli)
    monkeypatch.setattr(hi, "llm_predict", llm)
    monkeypatch.setattr(requests, "post", no_network)
    state["engine"] = H.HybridEngine(service=H.load_service(tmp_path / "safety.db"))
    return state


def test_missing_env_names_variables_and_calls_nothing(monkeypatch):
    for k in H.ENV:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError) as e:
        H.HybridEngine()
    assert all(k in str(e.value) for k in H.ENV)


def test_launcher_rejects_bad_values_without_echoing_them():
    from webdemo import run_hybrid
    answers = iter(["SECRETKEY-aaaaaaaaaaaa", "https://a.example", "x", "SECRETKEY-aaaaaaaaaaaa", "https://b.example", "SECRETKEY-bbbbbbbbbbbb"])
    env, printed = {}, []
    run_hybrid.collect(env, hidden=lambda _: next(answers), shown=lambda _: "dep", out=printed.append)
    assert set(env) == set(H.ENV) and env["AZURE_NLI_ENDPOINT"] == "https://a.example"
    assert not any("SECRETKEY" in line for line in printed)


def test_nli_only_result(fake):
    r = fake["engine"].verify_claim(SIMPLE)
    assert (r["v"], r["by"], r["conf"], len(r["ev"])) == ("neu", "1차 모델", None, 3)
    assert r["rid"]


def test_llm_confirms_or_overrides_support(fake):
    fake["probs"], fake["llm"] = [0.9, 0.08, 0.02], "근거 있음"
    r = fake["engine"].verify_claim(NUMBER)
    assert (r["v"], r["by"]) == ("ent", "1차 모델 + GPT 확인")
    fake["llm"] = "근거와 모순"
    r = fake["engine"].verify_claim(NUMBER)
    assert (r["v"], r["by"]) == ("con", "GPT 재검토") and "가짜 이유" in r["why"]
    fake["llm"] = "판단 불가"
    r = fake["engine"].verify_claim(NUMBER)
    assert r["v"] == "neu" and len(r["ev"]) == 3


def test_failure_holds_then_blocks_and_stops_calling_model(fake):
    fake["probs"], fake["llm_error"] = [0.9, 0.08, 0.02], TimeoutError("x")
    eng = fake["engine"]
    got = [eng.verify_claim(NUMBER) for _ in range(3)]
    assert [r["v"] for r in got] == ["hold", "hold", "stop"]
    assert all(r["ev"] == [] for r in got)
    before = fake["calls"]
    assert eng.verify_claim(SIMPLE)["v"] == "stop" and fake["calls"] == before
    assert eng.monitoring()["status"] == "BLOCKED"


def test_api_health_and_verify(fake, monkeypatch):
    monkeypatch.delenv("DEMO_REPLAY", raising=False)
    monkeypatch.setattr(webapp.app.state, "engine_factory", lambda: fake["engine"], raising=False)
    with TestClient(webapp.app) as c:
        h = c.get("/api/health").json()
        assert h["ok"] and h["engine"] == "hybrid" and h["monitoring"]["status"] == "NORMAL"
        d = c.post("/api/verify", json={"text": SIMPLE}).json()
        assert [x["v"] for x in d["claims"]] == ["neu"] and "replayed" not in d
        assert c.post("/api/recover").status_code in (404, 405)


def test_record_keeps_model_verdicts_and_replays(fake, monkeypatch, tmp_path):
    cands = [{"text": SIMPLE, "expect": "neu"}, {"text": NUMBER, "expect": "con"}]   # 둘째는 가짜 모델이 neu 를 내므로 빠져야 한다
    cache, post = str(tmp_path / "c.json"), str(tmp_path / "p.txt")
    rows, text, meta = record.record(fake["engine"], cands, {"neu": 1, "con": 1}, cache, post)
    assert text == SIMPLE and meta["candidates_run"] == 2 and meta["candidates_as_expected"] == 1

    def broken():
        raise RuntimeError("키 없음")

    monkeypatch.setenv("DEMO_REPLAY", cache)
    monkeypatch.setattr(webapp.app.state, "engine_factory", broken, raising=False)
    with TestClient(webapp.app) as c:
        d = c.post("/api/verify", json={"text": SIMPLE + "\n"}).json()
        assert d["replayed"] and d["claims"][0]["v"] == "neu"
        assert c.post("/api/verify", json={"text": NUMBER}).status_code == 503
    assert replay.lookup(replay.load(cache), NUMBER) is None


def test_admin_recover_needs_confirmation_and_health_check(fake):
    fake["probs"], fake["llm_error"] = [0.9, 0.08, 0.02], TimeoutError("x")
    eng = fake["engine"]
    for _ in range(3):
        eng.verify_claim(NUMBER)
    run = lambda answer, ok: admin.main(["recover"], ask=lambda _: answer, service=eng.service, check=lambda: ok)
    assert run("아니", True) == 1 and eng.monitoring()["status"] == "BLOCKED"
    assert run("복구", False) == 1 and eng.monitoring()["status"] == "BLOCKED"
    assert run("복구", True) == 0 and eng.monitoring()["status"] == "NORMAL"
