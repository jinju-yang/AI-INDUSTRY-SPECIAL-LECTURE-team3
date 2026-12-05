"""Hybrid C 판정 엔진: 팀원의 final_model(고치지 않음)을 FactCheckService.verify() 로만 호출한다.
주장 추출은 기존 웹과 같다. 판정은 Azure ML NLI + 선택적 GPT-4.1-mini 재검토 + Safety Controller.
키는 환경변수로만 읽고, 하나라도 비어 있으면 Azure 를 부르지 않고 어떤 변수가 비었는지 알려준다."""
import json, os, sys
from webdemo.claims import MAX_CLAIMS, candidate_claims, normalize_text
from webdemo.why import make_why, short_source

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "final_model")
ENV = ("AZURE_NLI_ENDPOINT", "AZURE_NLI_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_KEY", "AZURE_OPENAI_DEPLOYMENT")
V = {"근거 있음": "ent", "판단 불가": "neu", "근거와 모순": "con"}
SCORE = {"ent": "entailment", "neu": "neutral", "con": "contradiction"}
WHY_HOLD = "판정 중에 오류가 있어 결과를 내지 않았어요. 근거가 부족하다는 뜻은 아니에요. 잠시 뒤 다시 시도해 주세요."
WHY_STOP = "오류가 기준을 넘어 안전장치가 자동 판정을 멈췄어요. 관리자가 점검한 뒤 다시 시작할 수 있어요."


def missing_env():
    return [k for k in ENV if not os.environ.get(k)]


def db_path():
    p = os.environ.get("SAFETY_DB") or os.path.join(ROOT, "runtime", "safety.db")
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    return p


def use_package():
    """final_model 폴더를 import 경로 뒤에 붙인다(안의 factcheck.py 는 루트의 것과 같다)."""
    if PKG not in sys.path:
        sys.path.append(PKG)


def load_service(path=None):
    use_package()
    from service import FactCheckService          # 환경변수는 import 시점에 읽힌다
    return FactCheckService(path or db_path())


class HybridEngine:
    name = "hybrid"

    def __init__(self, service=None):
        if service is None:
            missing = missing_env()
            if missing:
                raise RuntimeError("Azure 설정이 없어 판정을 시작하지 않았어요. 비어 있는 환경변수: " + ", ".join(missing))
            service = load_service()
        self.service = service
        self.corpus = json.load(open(os.path.join(PKG, "data", "corpus_team.json"), encoding="utf-8"))

    def evidence_item(self, eid):                  # eid 는 1부터
        c = self.corpus[eid - 1]
        return {"n": f"근거{eid}", "s": short_source(c.get("source", "")), "t": c["text"]}

    def verify_claim(self, claim, threshold=None):
        """threshold 는 쓰지 않는다(Hybrid C 의 임계값은 final_model 코드에 고정)."""
        r = self.service.verify(claim)             # 반드시 이 경로로: 직접 호출하면 Safety Controller 를 우회한다
        out = {"text": claim, "conf": None, "ev": [], "rid": r.get("request_id")}
        label = r.get("final_label")
        if r.get("status") == "blocked":
            return {**out, "v": "stop", "why": WHY_STOP, "by": "안전장치"}
        if r.get("status") != "completed" or label not in V:
            return {**out, "v": "hold", "why": WHY_HOLD, "by": "안전장치"}
        v = V[label]
        llm = r.get("decision_source") == "LLM"
        pool = (r.get("llm_retrieved_ids") if llm else r.get("nli_retrieved_ids")) or []
        lead = r["evidence"]["id"] if r.get("evidence") else pool[0]
        ev = [self.evidence_item(i) for i in [lead] + [i for i in pool if i != lead]]
        if llm:
            why, by = f"GPT 재검토 소견: {r.get('reason')}", "GPT 재검토"
        else:
            why = make_why(v, claim, ev, float(r["nli_scores"][SCORE[v]]))
            by = "1차 모델 + GPT 확인" if r.get("llm_called") else "1차 모델"
        return {**out, "v": v, "why": why, "ev": ev, "by": by}

    def verify_text(self, text, threshold=None, max_claims=MAX_CLAIMS):
        text = normalize_text(text)
        uniq = candidate_claims(text)
        out = []
        for n, c in enumerate(uniq[:max_claims], 1):      # Safety Controller 가 한 번에 한 건씩 처리한다
            r = self.verify_claim(c)
            r["id"] = f"c{n}"
            out.append(r)
        return text, out, len(uniq)

    def monitoring(self):
        s = self.service.monitoring_status()
        return {k: s.get(k) for k in ("status", "block_reason", "warnings", "requests", "failures", "llm_routed")}
