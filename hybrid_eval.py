"""BERT(도메인 학습 OOF) + LLM(gpt-4.1-mini zero-shot) 결합 규칙 오프라인 평가. 새 학습/LLM 호출 없음, CPU로 수 초.

실행: python hybrid_eval.py   ->  data/hybrid_eval.csv, docs/hybrid_eval.md
BERT 예측 출처 2가지를 모두 평가한다(같은 설정의 서로 다른 실행이라 차이가 곧 실행 간 흔들림의 크기를 보여준다):
  oof_md   : data/oof_cv_pred_model_develop.json  (feat/model-develop 재실행분)
  ko_domain: data/final_out.json PRED['ko_domain'] (e613201 시점 실행분, 라벨만 있음)
"""
import csv, json, os
from eval_utils import *

ROOT_ = os.path.dirname(os.path.abspath(__file__))
I2K = [ENT, NEU, CON]


def rule_a(b, l):  # BERT=근거 있음 인데 LLM=판단 불가 -> 판단 불가로 내림
    return NEU if (b == ENT and l == NEU) else b

def rule_b(b, l):  # LLM=모순 -> 모순으로 올림
    return CON if l == CON else b

def rule_c(b, l):  # 일치할 때만 확정, 불일치는 판단 불가
    return b if b == l else NEU

def rule_d(b, l):  # a + b
    return rule_b(rule_a(b, l), l)

RULES = [("BERT 단독", lambda b, l: b), ("LLM 단독", lambda b, l: l),
         ("a) 근거있음→LLM 판단불가면 내림", rule_a), ("b) LLM 모순이면 모순으로 올림", rule_b),
         ("c) 일치만 확정, 불일치=판단불가", rule_c), ("d) a+b", rule_d)]


def evaluate(rows, bert_labels, source):
    out = []
    for subset_name, sel in [("전체333", lambda r: True), ("라벨러일치243", lambda r: r["agree"])]:
        ix = [i for i, r in enumerate(rows) if sel(r)]
        sub = [rows[i] for i in ix]
        gold = [r["gold"] for r in sub]
        base = [bert_labels[i] for i in ix]
        for name, fn in RULES:
            pred = [fn(bert_labels[i], rows[i]["llm"]) for i in ix]
            m = metrics(gold, pred)
            (lo_a, hi_a), (lo_f, hi_f) = group_bootstrap_diff(sub, base, pred)
            m.update(bert_source=source, subset=subset_name, rule=name,
                     d_acc=m["acc"] - metrics(gold, base)["acc"], d_acc_lo=lo_a, d_acc_hi=hi_a,
                     d_f1=m["macro_f1"] - metrics(gold, base)["macro_f1"], d_f1_lo=lo_f, d_f1_hi=hi_f)
            out.append(m)
    return out


def verdict(lo, hi):
    return "개선(구간 0 초과)" if lo > 0 else "악화(구간 0 미만)" if hi < 0 else "차이 불분명"


def main():
    rows = load_merged()
    fo = json.load(open(os.path.join(ROOT_, "data", "final_out.json"), encoding="utf-8"))
    kd = [I2K[i] for i in fo["PRED"]["ko_domain"]]
    res = evaluate(rows, [r["bert"] for r in rows], "oof_md") + evaluate(rows, kd, "ko_domain")
    cols = ["bert_source", "subset", "rule", "n", "acc", "macro_f1", "rec_ent", "rec_neu", "rec_con", "risky", "pred_ent",
            "missed_con", "n_con", "d_acc", "d_acc_lo", "d_acc_hi", "d_f1", "d_f1_lo", "d_f1_hi"]
    with open(os.path.join(ROOT_, "data", "hybrid_eval.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for m in res:
            w.writerow({k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in cols})

    md = ["# BERT + LLM 결합 규칙 오프라인 평가", "",
          "새 학습·LLM 호출 없이 기존 OOF 예측(글 단위 GroupKFold 5)과 gpt-4.1-mini zero-shot 예측(`data/llm_pred_v7.json`)을 주장 ID로 합쳐 규칙만 바꿔 비교했다. "
          "재현: `python hybrid_eval.py`. 원자료: `data/hybrid_eval.csv`.", "",
          "- **위험 오류**: 정답이 근거 있음이 아닌데 `근거 있음`으로 판정한 건수(괄호는 `근거 있음` 예측 총수).",
          "- **놓친 모순**: 정답이 모순인데 모순으로 못 잡은 건수.",
          "- **Δ(vs BERT)**: BERT 단독 대비 차이와, 글(URL) 단위 부트스트랩(2000회) 95% 구간. 구간이 0을 포함하면 \"차이 불분명\"으로 본다.",
          "- LLM 예측 중 C275 1건은 `filtered=True`(콘텐츠 필터)로 판단 불가 처리된 값을 그대로 썼다.", ""]
    for src, desc in [("oof_md", "BERT = feat/model-develop 재실행 OOF (`oof_cv_pred_model_develop.json`) — **주 결과**"),
                      ("ko_domain", "BERT = e613201 시점 실행 OOF (`final_out.json` PRED.ko_domain) — 재현성 점검용")]:
        md += [f"## {desc}", ""]
        for sub in ["전체333", "라벨러일치243"]:
            ms = [m for m in res if m["bert_source"] == src and m["subset"] == sub]
            md += [f"### {sub} (n={ms[0]['n']})", "",
                   "| 규칙 | 정확도 | macro-F1 | recall 근거있음 | recall 판단불가 | recall 모순 | 위험 오류 | 놓친 모순 | Δacc [95%] | ΔF1 [95%] | 판정 |",
                   "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|"]
            for m in ms:
                base = m["rule"] == "BERT 단독"
                da = "-" if base else f"{m['d_acc']:+.3f} [{m['d_acc_lo']:+.3f}, {m['d_acc_hi']:+.3f}]"
                df = "-" if base else f"{m['d_f1']:+.3f} [{m['d_f1_lo']:+.3f}, {m['d_f1_hi']:+.3f}]"
                v = "-" if base else (verdict(m["d_f1_lo"], m["d_f1_hi"]) if m["rule"] != "LLM 단독" else verdict(m["d_f1_lo"], m["d_f1_hi"]))
                md.append(f"| {m['rule']} | {m['acc']:.3f} | {m['macro_f1']:.3f} | {m['rec_ent']:.2f} | {m['rec_neu']:.2f} | {m['rec_con']:.2f} | "
                          f"{m['risky']} ({m['pred_ent']}) | {m['missed_con']}/{m['n_con']} | {da} | {df} | {v} |")
            md.append("")
    md += ["## 해석 시 주의", "",
           "- 판정 열은 **macro-F1 차이**의 부트스트랩 구간 기준이다. 정확도 구간은 같은 행의 Δacc 열을 따로 본다.",
           "- 규칙 4개와 BERT 출처 2개를 같은 333건에서 비교했으므로, 가장 좋아 보이는 규칙을 고르는 행위 자체에 약한 선택 편향이 있다(독립 테스트셋 없음).",
           "- BERT 예측 두 출처는 같은 설정의 별개 실행인데도 예측이 일부 다르다(전체 333건 중 약 60건). 규칙 간 차이가 이 정도 안쪽이면 의미를 두지 않는다.",
           "- LLM은 학습을 거치지 않아 누수가 없고, BERT는 OOF라 누수가 없다. 두 예측을 사후에 합치는 규칙에는 파라미터가 없어 과적합 위험은 작다.", ""]
    open(os.path.join(ROOT_, "docs", "hybrid_eval.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
