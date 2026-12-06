"""근거 3개의 확률을 하나의 판정으로 합치는 규칙을 OOF 확률(pred_v8.json, 시드 3개)로 오프라인 비교한다. 학습·LLM 호출 없음.

  python agg_eval.py   -> docs/agg_eval.md

입력: pred_v8.json {"42": {"pred": [...], "probs": [[[ent,neu,con]*3 근거]*333]}, ...}, 정답 = v7 라벨 + 재검토 CSV(apply_review) = v8 라벨.
검색 점수는 factcheck.Retriever 로 다시 계산한다(근거 순서는 OOF 생성 때와 같은 top-3).
"""
import json, os, subprocess, sys
import numpy as np
from eval_utils import metrics, L

ROOT = os.path.dirname(os.path.abspath(__file__))
K = {"ent": 0, "neu": 1, "con": 2}


def load():
    claims = json.load(open(os.path.join(ROOT, "out", "team_claims_v8.json"), encoding="utf-8"))
    pred = json.load(open(os.path.join(ROOT, "pred_v8.json"), encoding="utf-8"))
    from factcheck import Retriever
    corpus = json.load(open(os.path.join(ROOT, "data", "corpus_team.json"), encoding="utf-8"))
    R = Retriever(corpus)
    S = np.array([[s for _, s in R.search(c["claim"], 3)] for c in claims])        # (n, 3) 검색 점수(쿼리별 min-max)
    P = {seed: np.array(v["probs"]) for seed, v in pred.items()}                   # (n, 3근거, 3클래스)
    return claims, S, P, pred


def decide(be, bc, th_e=0.5, th_c=0.5):
    out = np.full(len(be), L[1], dtype=object)
    e_ok, c_ok = be >= th_e, bc >= th_c
    out[e_ok & ~c_ok] = L[0]; out[c_ok & ~e_ok] = L[2]
    both = e_ok & c_ok
    out[both] = np.where(be[both] >= bc[both], L[0], L[2])
    return out


def rule_max(P, S, **kw):                       # 현재 규칙: 근거 3개 중 최대
    return decide(P[:, :, 0].max(1), P[:, :, 2].max(1), **kw)


def rule_top(n):                                # 검색 상위 n개 근거만
    return lambda P, S, **kw: decide(P[:, :n, 0].max(1), P[:, :n, 2].max(1), **kw)


def rule_minscore(tau):                         # 검색 점수가 tau 미만인 근거는 판정에서 제외(1순위는 항상 포함)
    def f(P, S, **kw):
        keep = (S >= tau); keep[:, 0] = True
        be = np.where(keep, P[:, :, 0], 0).max(1); bc = np.where(keep, P[:, :, 2], 0).max(1)
        return decide(be, bc, **kw)
    return f


def rule_mean(P, S, **kw):                      # 근거별 확률 평균
    M = P.mean(1)
    return decide(M[:, 0], M[:, 2], **kw)


def rule_wmean(P, S, **kw):                     # 검색 점수 가중 평균
    w = S / S.sum(1, keepdims=True)
    M = (P * w[:, :, None]).sum(1)
    return decide(M[:, 0], M[:, 2], **kw)


def rule_con_top1_only(P, S, **kw):             # 근거 있음은 3개 중 최대, 모순은 검색 1순위 근거에서만 인정
    return decide(P[:, :, 0].max(1), P[:, 0, 2], **kw)


def rule_con_needs_ent_low(P, S, **kw):         # 모순이면서 1순위 근거가 '근거 있음'(>=0.5)이면 모순을 취소
    lab = rule_max(P, S, **kw)
    top_ent = P[:, 0, 0] >= 0.5
    lab = np.where((lab == L[2]) & top_ent, L[0], lab)
    return lab


RULES = [("현재: 근거 3개 중 최대 확률", rule_max), ("검색 1순위 근거만", rule_top(1)), ("검색 상위 2개 근거만", rule_top(2)),
         ("검색 점수 0.3 미만 근거 제외", rule_minscore(0.3)), ("검색 점수 0.5 미만 근거 제외", rule_minscore(0.5)),
         ("근거별 확률 평균", rule_mean), ("검색 점수 가중 평균", rule_wmean),
         ("모순은 1순위 근거에서만", rule_con_top1_only), ("1순위가 근거있음이면 모순 취소", rule_con_needs_ent_low)]


def main():
    claims, S, P, pred = load()
    gold = np.array([c["final"] for c in claims], dtype=object)
    agree = np.array([bool(c.get("agree")) for c in claims])
    seeds = sorted(P)
    # 정합성: 현재 규칙이 Colab 의 OOF 예측(임계값 0.5)과 같은지
    idx = np.array(L, dtype=object)
    same = [int(np.sum(rule_max(P[s], S) == idx[np.array(pred[s]["pred"])])) for s in seeds]
    print("현재 규칙 재현(예측 일치 건수 / 333):", same)
    rows = []
    for name, fn in RULES:
        per = []
        for s in seeds:
            lab = fn(P[s], S)
            m = metrics(gold, lab)
            m["false_con"] = int(np.sum((lab == L[2]) & (gold != L[2])))            # 모순이 아닌데 모순으로 판정
            m["con_prec"] = float(np.sum((lab == L[2]) & (gold == L[2])) / max(1, np.sum(lab == L[2])))
            per.append(m)
        mean = {k: float(np.mean([m[k] for m in per])) for k in ("acc", "macro_f1", "rec_ent", "rec_neu", "rec_con", "risky", "missed_con", "false_con", "con_prec")}
        sd = {k: float(np.std([m[k] for m in per], ddof=1)) for k in ("acc", "macro_f1")}
        rows.append((name, mean, sd))
    for name, m, sd in rows:
        print(f"{name:30s} acc {m['acc']:.3f}±{sd['acc']:.3f} F1 {m['macro_f1']:.3f}±{sd['macro_f1']:.3f} recall(근/판/모) {m['rec_ent']:.2f}/{m['rec_neu']:.2f}/{m['rec_con']:.2f} 위험 {m['risky']:.1f} 놓친모순 {m['missed_con']:.1f} 가짜모순 {m['false_con']:.1f} 모순정밀도 {m['con_prec']:.2f}")
    base = rows[0][1]
    md = ["# 근거 3개를 하나의 판정으로 합치는 규칙 비교", "",
          "`python agg_eval.py` (CPU). 입력: `pred_v8.json`의 근거별 OOF 확률(시드 42·43·44, 글 단위 5-fold), 정답은 v8 라벨(333건), 임계값 0.5. "
          "학습·LLM 호출 없이 같은 확률에 합치는 규칙만 바꾼 paired 비교다.", "",
          f"현재 규칙 재현 확인: 시드별 예측 일치 {same} / 333.", "",
          "- **가짜 모순** = 정답이 모순이 아닌데 `근거와 모순`으로 판정한 건수(화면에서 사용자가 이상하다고 느끼는 오류).",
          "- **위험 오류** = 정답이 근거 있음이 아닌데 `근거 있음`으로 판정, **놓친 모순** = 정답 모순 34건 중 못 잡은 수(시드 평균).", "",
          "| 규칙 | 정확도 | macro-F1 | recall 근거있음 | recall 판단불가 | recall 모순 | 위험 오류 | 놓친 모순 | 가짜 모순 | 모순 정밀도 |", "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for name, m, sd in rows:
        md.append(f"| {name} | {m['acc']:.3f}±{sd['acc']:.3f} | {m['macro_f1']:.3f}±{sd['macro_f1']:.3f} | {m['rec_ent']:.2f} | {m['rec_neu']:.2f} | {m['rec_con']:.2f} | "
                  f"{m['risky']:.1f} | {m['missed_con']:.1f}/34 | {m['false_con']:.1f} | {m['con_prec']:.2f} |")
    md += ["", "해석 주의: 같은 333건으로 규칙을 비교·선택했으므로 탐색적 결과다. 시드 3개 표준편차(약 ±0.013~0.016) 안쪽 차이는 \"차이 불분명\"으로 본다. "
           "검색 점수는 쿼리별 min-max 정규화 값이라 절대적인 관련도가 아니다(1순위는 항상 1.0 근처).", ""]
    open(os.path.join(ROOT, "docs", "agg_eval.md"), "w", encoding="utf-8").write("\n".join(md))


if __name__ == "__main__":
    main()
