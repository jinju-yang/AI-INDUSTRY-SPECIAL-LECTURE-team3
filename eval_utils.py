"""평가 공통 유틸 (numpy만 사용). hybrid_eval.py / threshold_eval.py 에서 공유한다.

OOF 입력: data/oof_cv_pred_model_develop.json  (feat/model-develop 의 results/model_develop/cv_pred.json 사본,
          글(URL) 단위 GroupKFold(5) out-of-fold, 필드: id, final, agree, fold, pred, ent, con(소수 2자리), top, ev)
LLM 입력: data/llm_pred_v7.json  (gpt-4.1-mini zero-shot, id/label/filtered)
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
L = ["근거 있음", "판단 불가", "근거와 모순"]
ENT, NEU, CON = L
OOF_PATH = os.path.join(ROOT, "data", "oof_cv_pred_model_develop.json")
LLM_PATH = os.path.join(ROOT, "data", "llm_pred_v7.json")
CLAIMS_PATH = os.path.join(ROOT, "data", "team_claims_v7.json")


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_merged():
    """주장 ID 기준으로 OOF(BERT)·LLM·팀 라벨(+URL)을 합쳐 dict 리스트로 반환. ID 불일치 시 예외."""
    oof = {r["id"]: r for r in _load(OOF_PATH)}
    llm = {r["id"]: r for r in _load(LLM_PATH)}
    claims = _load(CLAIMS_PATH)
    rows = []
    for c in claims:
        i = c["id"]
        if i not in oof or i not in llm:
            raise KeyError(f"주장 ID {i} 가 OOF 또는 LLM 예측에 없음")
        assert oof[i]["final"] == c["final"], f"{i}: OOF의 라벨과 team_claims_v7 라벨이 다름"
        rows.append(dict(id=i, url=c["url"], gold=c["final"], agree=bool(c["agree"]),
                         bert=oof[i]["pred"], ent=float(oof[i]["ent"]), con=float(oof[i]["con"]),
                         llm=llm[i]["label"], llm_filtered=bool(llm[i].get("filtered")), fold=oof[i]["fold"]))
    return rows


def metrics(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    n = len(gold)
    f1s, rec = [], {}
    for k in L:
        tp = np.sum((gold == k) & (pred == k)); fp = np.sum((gold != k) & (pred == k)); fn = np.sum((gold == k) & (pred != k))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0); rec[k] = r
    return dict(n=n, acc=float(np.mean(gold == pred)), macro_f1=float(np.mean(f1s)),
                rec_ent=rec[ENT], rec_neu=rec[NEU], rec_con=rec[CON],
                risky=int(np.sum((pred == ENT) & (gold != ENT))),          # 위험 오류: 근거 없는데 '근거 있음'
                pred_ent=int(np.sum(pred == ENT)),
                missed_con=int(np.sum((gold == CON) & (pred != CON))), n_con=int(np.sum(gold == CON)))


def group_bootstrap_diff(rows, pred_a, pred_b, n_boot=2000, seed=0):
    """글(URL) 단위 부트스트랩으로 (b - a) 의 acc / macro-F1 차이 95% 구간. 같은 데이터에 대한 paired 비교."""
    rng = np.random.default_rng(seed)
    urls = sorted({r["url"] for r in rows})
    idx_by = {u: [] for u in urls}
    for i, r in enumerate(rows):
        idx_by[r["url"]].append(i)
    gold = np.array([r["gold"] for r in rows]); a = np.array(pred_a); b = np.array(pred_b)
    da, df = [], []
    for _ in range(n_boot):
        pick = rng.choice(len(urls), len(urls), replace=True)
        ix = np.concatenate([idx_by[urls[j]] for j in pick])
        ma, mb = metrics(gold[ix], a[ix]), metrics(gold[ix], b[ix])
        da.append(mb["acc"] - ma["acc"]); df.append(mb["macro_f1"] - ma["macro_f1"])
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return q(da), q(df)
