"""판정 엔진: 주장 선택(규칙) -> 근거 검색 top-3(BM25 + 글자 n-gram) -> BERT 판정(근거마다 softmax) -> 임계값 규칙.
기존 코드 재사용: factcheck.extract_claims(webdemo.split 에서 줄 덩어리마다 적용)/Retriever, domain_train.Scorer, verify_pipeline.decide_thresholds.
LLM 은 쓰지 않는다. 해설은 webdemo.why 의 규칙 템플릿."""
import json, os, re
from factcheck import Retriever
from domain_train import Scorer
from verify_pipeline import decide_thresholds
from webdemo.split import extract_claims_by_line
from webdemo.why import make_why, short_source

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_CLAIMS = 12
# 모순 판정에 쓸 근거. 기본: 검색 1순위 근거만. OOF 3시드 평가(docs/agg_eval.md)에서 가짜 모순 13.3 -> 5.0건, 모순 정밀도 0.29 -> 0.42.
# DEMO_CON_ANY=1 이면 예전처럼 근거 3개 중 최대 확률을 쓴다.
CON_ANY = os.environ.get("DEMO_CON_ANY", "0") == "1"
V = {"근거 있음": "ent", "판단 불가": "neu", "근거와 모순": "con"}


def normalize_text(text):
    """공백을 정리해 문장이 원문의 부분 문자열로 남게 한다(화면의 '원문에서 보기'용)."""
    return re.sub(r"[ \t ]+", " ", re.sub(r"\r\n?", "\n", text or "")).strip()


class Engine:
    def __init__(self, model_dir=None, corpus_path=None, threshold=None, scorer=None, retriever=None):
        self.model_dir = model_dir or os.environ.get("DEMO_MODEL_DIR") or os.path.join(ROOT, "models", "final_model")
        self.corpus_path = corpus_path or os.path.join(ROOT, "data", "corpus_team.json")
        self.threshold = float(threshold if threshold is not None else os.environ.get("DEMO_THRESHOLD", 0.5))
        self.corpus = json.load(open(self.corpus_path, encoding="utf-8"))
        self.retriever = retriever or Retriever(self.corpus)
        if scorer is None:
            if not os.path.isdir(self.model_dir):
                raise FileNotFoundError(
                    f"모델 폴더가 없어요: {self.model_dir}\nColab에서 만든 final_model.zip 을 풀어 models/final_model 에 두세요 (README 참고).")
            scorer = Scorer.from_dir(self.model_dir, 192)
        self.scorer = scorer

    def evidence_item(self, idx):
        c = self.corpus[idx]
        return {"n": f"근거{idx + 1}", "s": short_source(c.get("source", "")), "t": c["text"]}

    def verify_claim(self, claim, threshold=None, k=3):
        th = self.threshold if threshold is None else threshold
        hits = self.retriever.search(claim, k)
        P = self.scorer.proba_batch([self.corpus[i]["text"] for i, _ in hits], claim)     # 열: 0 근거있음, 1 판단불가, 2 모순
        items = [self.evidence_item(i) for i, _ in hits]
        def lead_idx(col):      # 확률이 거의 같으면(최대-0.02 이내) 검색 순위가 높은 근거를 대표로
            top = float(P[:, col].max())
            return next(j for j in range(len(P)) if P[j, col] >= top - 0.02)
        ie, inn = lead_idx(0), lead_idx(1)
        be = float(P[:, 0].max())                               # 근거 있음: 근거 3개 중 최대 확률(기존 decide 와 동일)
        if CON_ANY:                                             # 예전 방식(근거 3개 중 최대)으로 되돌리는 스위치
            ic, bc = lead_idx(2), float(P[:, 2].max())
        else:                                                   # 모순: 검색 1순위 근거에서만 인정(관련 없는 근거 하나가 판정을 뒤집는 것을 막는다)
            ic, bc = 0, float(P[0, 2])
        label = decide_thresholds(be, bc, th, th)           # th 미만이면 판단 불가, 아니면 큰 쪽
        v = V[label]
        lead, conf = {"ent": (ie, be), "con": (ic, bc), "neu": (0, float(P[:, 1].max()))}[v]   # 판단 불가는 검색 1순위 근거를 대표로
        order = [lead] + [j for j in range(len(items)) if j != lead]
        ev = [items[j] for j in order]
        return {"text": claim, "v": v, "conf": round(conf, 4), "why": make_why(v, claim, ev, conf), "ev": ev,
                "probs": {"ent": round(be, 4), "neu": round(float(P[:, 1].max()), 4), "con": round(bc, 4)}}

    def verify_text(self, text, threshold=None, max_claims=MAX_CLAIMS):
        text = normalize_text(text)
        claims = extract_claims_by_line(text)             # 줄바꿈도 문장 경계로 본다(webdemo/split.py)
        seen, uniq = set(), []
        for c in claims:                                   # 같은 문장 중복 제거, 문서 순서 유지
            if c.rstrip().endswith(("?", "？")):            # 질문·소제목('…무엇이 다를까?')은 사실 주장이 아니라 제외
                continue
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        out = []
        for n, c in enumerate(uniq[:max_claims], 1):
            r = self.verify_claim(c, threshold)
            r["id"] = f"c{n}"
            out.append(r)
        return text, out, len(uniq)
