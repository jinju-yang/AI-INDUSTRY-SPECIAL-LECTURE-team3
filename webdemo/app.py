"""FastAPI: POST /api/verify, GET /api/health, 정적 화면(demo_ui) 함께 서빙.  실행: uvicorn webdemo.app:app --port 8000
DEMO_ENGINE=bert(기본, 내 컴퓨터의 모델) | hybrid(Azure NLI + GPT 재검토 + 안전장치)
DEMO_REPLAY=파일 : webdemo.record 로 저장해 둔 실제 실행 결과를 같은 입력에 재생"""
import os
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from webdemo import replay
from webdemo.fetch import FetchError, fetch_article

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_TEXT = 20000     # 입력 글 길이 제한(글자)


class VerifyIn(BaseModel):
    text: Optional[str] = None
    url: Optional[str] = None
    threshold: Optional[float] = Field(default=None, ge=0.3, le=0.99)


def err(status, msg):
    return JSONResponse(status_code=status, content={"error": msg})


def engine_name():
    return os.environ.get("DEMO_ENGINE", "bert").strip().lower()


def default_factory():
    name = engine_name()
    if name == "hybrid":
        from webdemo.hybrid_engine import HybridEngine
        return HybridEngine
    if name == "bert":
        from webdemo.engine import Engine
        return Engine
    raise ValueError(f"DEMO_ENGINE 은 bert 또는 hybrid 여야 해요: {name}")


@asynccontextmanager
async def lifespan(app):
    app.state.engine, app.state.load_error = None, None
    app.state.replay = replay.load(os.environ.get("DEMO_REPLAY"))
    try:
        factory = getattr(app.state, "engine_factory", None) or default_factory()
        app.state.engine = factory()
    except Exception as e:                # 모델이나 키가 없어도 화면은 뜨고, 요청 시 안내 메시지를 낸다
        app.state.load_error = str(e)
        print("[webdemo] 엔진 로드 실패:", str(e).splitlines()[0])
    yield


app = FastAPI(title="GLP-1 팩트체커 시연", lifespan=lifespan)


@app.get("/api/health")
def health():
    eng = app.state.engine
    out = {"ok": eng is not None, "error": app.state.load_error, "engine": getattr(eng, "name", engine_name())}
    if eng is not None and hasattr(eng, "monitoring"):
        out["monitoring"] = eng.monitoring()          # 개수와 상태만. 복구·위험 오류 기록은 웹에 열지 않는다(webdemo.admin)
    return out


@app.post("/api/verify")
def verify(body: VerifyIn):
    text, url = (body.text or "").strip(), (body.url or "").strip()
    if bool(text) == bool(url):
        return err(400, "글 본문 또는 URL 중 하나만 입력해 주세요.")
    saved = replay.lookup(app.state.replay, url or text)
    if saved:
        return saved
    eng = app.state.engine
    if eng is None:
        return err(503, app.state.load_error or "모델이 아직 준비되지 않았어요.")
    title, source = "입력한 글", "text"
    if url:
        try:
            title, text = fetch_article(url)
        except FetchError as e:
            return err(422, str(e))
        source = "url"
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT]
    if len(text) < 10:
        return err(400, "글이 너무 짧아요.")
    body_text, claims, n_all = eng.verify_text(text, body.threshold)
    return {"title": title or "입력한 글", "claims": claims, "source": source, "text": body_text,
            "n_candidates": n_all, "truncated": n_all > len(claims)}


_demo = os.path.join(ROOT, "demo_ui")
if os.path.isdir(_demo):
    app.mount("/", StaticFiles(directory=_demo, html=True), name="ui")
