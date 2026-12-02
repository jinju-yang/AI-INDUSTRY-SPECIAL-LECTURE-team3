"""Streamlit 연결용 최종 추론 파이프라인.

    from verify_pipeline import verify_post
    results = verify_post("게시글 본문 ...")
    for r in results:
        print(r["label"], r["confidence"], r["reason"], [e["id"] for e in r["evidence"]])

흐름: 문장 분리 -> 규칙 기반 주장 선택(factcheck.extract_claims) -> 하이브리드 검색 top-k
      -> BERT 확률(근거마다 [근거있음, 판단불가, 모순]) -> 클래스별 임계값 판정 -> (선택) LLM 결합 규칙

설정은 verify_config.json 에서 바꾼다(코드 수정 불필요):
  active_preset  사용할 프리셋 이름
  presets.<이름> {th_ent, th_con, combine}
     th_ent / th_con : 근거있음 / 모순 임계값 (둘 다 0.5 이면 기존 factcheck.decide 와 동일)
     combine         : none | a | b | c | d   (docs/hybrid_eval.md 의 BERT+LLM 결합 규칙. none 이면 LLM을 호출하지 않는다)
함수 인자 preset=/th_ent=/th_con=/combine= 으로 호출 시점에 덮어쓸 수도 있다.

LLM(Azure OpenAI)은 환경변수 AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_KEY / AZURE_OPENAI_DEPLOYMENT 로만 읽는다.
키가 없으면 결합 규칙을 건너뛰고 BERT 판정만 쓰며, 그 사실을 각 결과의 reason 과 llm_status 에 적는다.
"""
import json, os, re, urllib.error, urllib.request
from hybrid_eval import rule_a, rule_b, rule_c, rule_d

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "verify_config.json")
KO = ["근거 있음", "판단 불가", "근거와 모순"]
ENT, NEU, CON = KO
COMBINE = {"none": None, "a": rule_a, "b": rule_b, "c": rule_c, "d": rule_d}


def _p(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def decide_thresholds(best_ent, best_con, th_ent, th_con):
    """클래스별 임계값 판정(한국어 라벨 반환). th_ent=th_con=th 이면 factcheck.decide(prob_list, th) 와 같은 결과."""
    e_ok, c_ok = best_ent >= th_ent, best_con >= th_con
    if not e_ok and not c_ok:
        return NEU
    if e_ok and (not c_ok or best_ent >= best_con):
        return ENT
    return CON


def _llm_label(claim, evidence_texts):
    """Azure OpenAI 로 3분류. 키가 없거나 호출이 실패하면 (None, 사유) 를 돌려준다. 키는 로그에 남기지 않는다."""
    ep, key, dep = (os.environ.get(k) for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_KEY", "AZURE_OPENAI_DEPLOYMENT"))
    if not (ep and key and dep):
        return None, "환경변수(AZURE_OPENAI_*) 없음"
    from llm_judge import SYSTEM, build_user
    ver = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
    url = f"{ep.rstrip('/')}/openai/deployments/{dep}/chat/completions?api-version={ver}"
    body = json.dumps({"temperature": 0, "max_tokens": 150, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_user(claim, list(enumerate(evidence_texts, 1)))}]}).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "api-key": key})
        r = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))
        txt = r["choices"][0]["message"]["content"]
        lab = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))["label"]
        return (lab, None) if lab in KO else (None, f"예상 밖의 LLM 라벨 {lab!r}")
    except urllib.error.HTTPError as e:          # 본문/헤더는 출력하지 않는다
        return None, f"LLM 호출 실패(HTTP {e.code})"
    except Exception as e:
        return None, f"LLM 호출 실패({type(e).__name__})"


class FinalVerifier:
    def __init__(self, config=None, scorer=None, retriever=None, llm_fn=None):
        """scorer: proba_batch(premises, claim)->(n,3) 를 가진 객체(테스트에서는 가짜를 주입). llm_fn(claim, texts)->(label|None, 사유)."""
        self.cfg = config or load_config()
        self.corpus = json.load(open(_p(self.cfg["corpus"]), encoding="utf-8"))
        if retriever is None:
            from factcheck import Retriever
            retriever = Retriever(self.corpus)
        self.retriever = retriever
        if scorer is None:
            from domain_train import Scorer
            mdir = _p(self.cfg["model_dir"])
            if not os.path.isdir(mdir):
                raise FileNotFoundError(f"모델 폴더 {mdir} 없음. `python train_final.py` 로 만들거나 README 의 재생성 방법을 보세요.")
            max_len = 192
            meta = os.path.join(mdir, "train_meta.json")
            if os.path.exists(meta):
                max_len = json.load(open(meta, encoding="utf-8")).get("max_len", 192)
            scorer = Scorer.from_dir(mdir, max_len)
        self.scorer = scorer
        self.llm_fn = llm_fn or _llm_label

    def settings(self, preset=None, th_ent=None, th_con=None, combine=None):
        s = dict(self.cfg["presets"][preset or self.cfg["active_preset"]])
        for k, v in (("th_ent", th_ent), ("th_con", th_con), ("combine", combine)):
            if v is not None:
                s[k] = v
        if s["combine"] not in COMBINE:
            raise ValueError(f"combine 은 {list(COMBINE)} 중 하나여야 함: {s['combine']!r}")
        return s

    def verify(self, text, claims=None, preset=None, th_ent=None, th_con=None, combine=None, top_k=None):
        from factcheck import extract_claims
        s = self.settings(preset, th_ent, th_con, combine)
        k = top_k or self.cfg.get("top_k", 3)
        out = []
        for claim in (claims if claims is not None else extract_claims(text)):
            hits = self.retriever.search(claim, k)
            P = self.scorer.proba_batch([self.corpus[i]["text"] for i, _ in hits], claim)
            ev = [dict(id=i, score=round(sc, 4), text=self.corpus[i]["text"], source=self.corpus[i].get("source", ""),
                       p_ent=float(p[0]), p_neu=float(p[1]), p_con=float(p[2])) for (i, sc), p in zip(hits, P)]
            be = max(ev, key=lambda e: e["p_ent"])
            bc = max(ev, key=lambda e: e["p_con"])
            bn = max(e["p_neu"] for e in ev)
            label = decide_thresholds(be["p_ent"], bc["p_con"], s["th_ent"], s["th_con"])
            bert_label = label
            if label == ENT:
                reason = (f"근거 [{be['id']}]에서 '근거 있음' 확률 {be['p_ent']:.2f}가 임계값 {s['th_ent']:.2f} 이상이고 "
                          f"모순 확률({bc['p_con']:.2f})보다 큼")
            elif label == CON:
                reason = (f"근거 [{bc['id']}]에서 '근거와 모순' 확률 {bc['p_con']:.2f}가 임계값 {s['th_con']:.2f} 이상이고 "
                          f"근거 있음 확률({be['p_ent']:.2f})보다 큼")
            else:
                reason = (f"근거 있음 {be['p_ent']:.2f}(임계값 {s['th_ent']:.2f}), 모순 {bc['p_con']:.2f}(임계값 {s['th_con']:.2f}) "
                          f"모두 기준 미만이라 판단 불가")
            llm_label, llm_status = None, "사용 안 함"
            if s["combine"] != "none":
                llm_label, err = self.llm_fn(claim, [e["text"] for e in ev])
                if llm_label is None:
                    llm_status = f"결합 규칙 {s['combine']} 생략: {err}"
                    reason += f" (LLM {err} → BERT 판정만 사용)"
                else:
                    llm_status = "사용"
                    label = COMBINE[s["combine"]](bert_label, llm_label)
                    if label != bert_label:
                        reason += f" → LLM '{llm_label}' 판단과 결합 규칙 {s['combine']}로 '{bert_label}'에서 '{label}'로 조정"
                    else:
                        reason += f" (LLM '{llm_label}', 결합 규칙 {s['combine']} 적용 후 변동 없음)"
            conf = {ENT: be["p_ent"], CON: bc["p_con"], NEU: bn}[label]   # 최종 라벨 클래스의 근거 3개 중 최대 확률
            out.append(dict(claim=claim, label=label, bert_label=bert_label, llm_label=llm_label, llm_status=llm_status,
                            confidence=round(float(conf), 4),
                            probs={"근거 있음": round(be["p_ent"], 4), "판단 불가": round(bn, 4), "근거와 모순": round(bc["p_con"], 4)},
                            evidence=ev, reason=reason, settings=s))
        return out


_CACHE = {}


def get_verifier(config_path=CONFIG_PATH):
    if config_path not in _CACHE:
        _CACHE[config_path] = FinalVerifier(load_config(config_path))
    return _CACHE[config_path]


def verify_post(text, **kw):
    """게시글 텍스트 -> 주장별 결과 리스트. kw: preset, th_ent, th_con, combine, top_k, claims, config_path"""
    cp = kw.pop("config_path", CONFIG_PATH)
    return get_verifier(cp).verify(text, **kw)


if __name__ == "__main__":
    import sys
    txt = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else json.load(
        open(os.path.join(ROOT, "data", "sample_post_glp1.json"), encoding="utf-8"))["text"]
    for r in verify_post(txt):
        print(f"[{r['label']}] ({r['confidence']:.2f}) {r['claim']}\n    사유: {r['reason']}\n    근거 top-{len(r['evidence'])}: {[e['id'] for e in r['evidence']]}")
