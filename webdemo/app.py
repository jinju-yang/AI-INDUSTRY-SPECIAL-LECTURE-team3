"""FastAPI: POST /api/verify, GET /api/health, 정적 화면(demo_ui) 함께 서빙.  실행: uvicorn webdemo.app:app --port 8000"""
import os
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from webdemo.fetch import FetchError, fetch_article

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_TEXT = 20000     # 입력 글 길이 제한(글자)


class VerifyIn(BaseModel):
    text: Optional[str] = None
    url: Optional[str] = None
    threshold: Optional[float] = Field(default=None, ge=0.3, le=0.99)


def err(status, msg):
    return JSONResponse(status_code=status, content={"error": msg})


@asynccontextmanager
async def lifespan(app):
    app.state.engine, app.state.load_error = None, None
    if not getattr(app.state, "engine_factory", None):
        from webdemo.engine import Engine
        app.state.engine_factory = Engine
    try:
        app.state.engine = app.state.engine_factory()
    except Exception as e:                # 모델이 없어도 화면은 뜨고, 요청 시 안내 메시지를 낸다
        app.state.load_error = str(e)
        print("[webdemo] 엔진 로드 실패:", str(e).splitlines()[0])
    yield


app = FastAPI(title="GLP-1 팩트체커 시연", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"ok": app.state.engine is not None, "error": app.state.load_error}


@app.post("/api/verify")
def verify(body: VerifyIn):
    text, url = (body.text or "").strip(), (body.url or "").strip()
    if bool(text) == bool(url):
        return err(400, "글 본문 또는 URL 중 하나만 입력해 주세요.")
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
