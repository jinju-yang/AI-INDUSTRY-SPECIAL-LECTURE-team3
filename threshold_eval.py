"""클래스별 임계값(근거 있음 th_e / 모순 th_c) 격자 탐색 + 글 단위 중첩 평가. CPU 수 초.

실행: python threshold_eval.py -> docs/threshold_eval.md, data/threshold_grid.csv, docs/threshold_eval_*.png

판정 규칙(th_e = th_c = 0.5 이면 factcheck.decide 와 동일):
  ent_ok = best_ent >= th_e, con_ok = best_con >= th_c
  둘 다 아니면 판단 불가 / 하나만이면 그쪽 / 둘 다면 확률이 큰 쪽
입력은 OOF 의 best_ent(max p_ent), best_con(max p_con)(소수 2자리 반올림 값).

누수 방지: 바깥 fold = OOF 생성에 쓴 글 단위 fold. 바깥 fold k 의 임계값은 나머지 4개 fold 의 OOF 예측만으로 고르고 fold k 에서 평가한다.
(전체 데이터 격자 곡선은 '탐색 곡선'이며 낙관적이다. 성능 주장은 중첩 결과로만 한다.)
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval_utils import *

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
GRID = sorted(set(np.round(np.arange(0.30, 1.0001, 0.05), 2).tolist() + [0.99]))
DELTAS = [0.01, 0.02, 0.03, 0.05]
ROOT_ = os.path.dirname(os.path.abspath(__file__))
KEYS = ["acc", "macro_f1", "rec_ent", "rec_neu", "rec_con", "risky", "pred_ent", "missed_con"]


def decide2(ent, con, te, tc):
    ent, con = np.asarray(ent), np.asarray(con)
    e_ok, c_ok = ent >= te, con >= tc
    out = np.full(len(ent), NEU, dtype=object)
    out[e_ok & ~c_ok] = ENT
    out[c_ok & ~e_ok] = CON
    both = e_ok & c_ok
    out[both] = np.where(ent[both] >= con[both], ENT, CON)
    return out


def grid_table(gold, ent, con):
    return {(te, tc): metrics(gold, decide2(ent, con, te, tc)) for te in GRID for tc in GRID}


def choose(tab, criterion):
    """criterion: 'maxF1' 또는 ('risk', delta): macro-F1 이 (최대-delta) 이상인 점들 중 위험 오류 최소(동률이면 macro-F1 큰 쪽, 그다음 0.5에 가까운 쪽)."""
    near = lambda k: abs(k[0] - .5) + abs(k[1] - .5)
    best_f1 = max(m["macro_f1"] for m in tab.values())
    if criterion == "maxF1":
        return max(tab, key=lambda k: (tab[k]["macro_f1"], -tab[k]["risky"], -near(k)))
    ok = [k for k, m in tab.items() if m["macro_f1"] >= best_f1 - criterion[1] - 1e-12]
    return min(ok, key=lambda k: (tab[k]["risky"], -tab[k]["macro_f1"], near(k)))


def main():
    rows = load_merged()
    gold = np.array([r["gold"] for r in rows], dtype=object)
    ent = np.array([r["ent"] for r in rows]); con = np.array([r["con"] for r in rows])
    fold = np.array([r["fold"] for r in rows]); agree = np.array([r["agree"] for r in rows])
    bert = np.array([r["bert"] for r in rows], dtype=object)
    mismatch = int(np.sum(decide2(ent, con, .5, .5) != bert))
    print("th=0.5 재현 불일치(반올림 영향):", mismatch)

    full = grid_table(gold, ent, con)
    with open(os.path.join(ROOT_, "data", "threshold_grid.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["th_ent", "th_con"] + KEYS)
        for (te, tc), m in full.items():
            w.writerow([te, tc] + [round(m[k], 4) if isinstance(m[k], float) else m[k] for k in KEYS])

    # ---- 중첩 평가 ----
    crits = {"macro-F1 최대": "maxF1"}
    for d in DELTAS:
        crits[f"위험오류 최소 (F1 손실 ≤{d:.2f})"] = ("risk", d)
    nested, chosen = {}, {}
    for name, cr in crits.items():
        pred = np.empty(len(rows), dtype=object)
        ch = []
        for k in sorted(set(fold)):
            tr, te_ = fold != k, fold == k
            tab = grid_table(gold[tr], ent[tr], con[tr])
            th = choose(tab, cr)
            ch.append(th)
            pred[te_] = decide2(ent[te_], con[te_], *th)
        nested[name], chosen[name] = pred, ch

    def summarize(pred, mask):
        sub = [r for r, m in zip(rows, mask) if m]
        m = metrics(gold[mask], pred[mask])
        b = metrics(gold[mask], bert[mask])
        (la, ha), (lf, hf) = group_bootstrap_diff(sub, bert[mask], pred[mask])
        m.update(d_acc=m["acc"] - b["acc"], d_f1=m["macro_f1"] - b["macro_f1"], d_acc_ci=(la, ha), d_f1_ci=(lf, hf))
        return m

    res = {}
    for sub_name, mask in [("전체333", np.ones(len(rows), bool)), ("라벨러일치243", agree)]:
        res[sub_name] = {"BERT 기본(th=0.5)": summarize(bert, mask)}
        for name in crits:
            res[sub_name]["중첩: " + name] = summarize(nested[name], mask)

    # ---- 그림 1: 히트맵 ----
    F = np.array([[full[(a, b)]["macro_f1"] for b in GRID] for a in GRID])
    R = np.array([[full[(a, b)]["risky"] for b in GRID] for a in GRID])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for a_, M, ttl, cm in [(ax[0], F, "macro-F1", "viridis"), (ax[1], R, "위험 오류 수 (근거 없는데 '근거 있음')", "viridis_r")]:
        im = a_.imshow(M, origin="lower", cmap=cm, aspect="auto")
        a_.set_xticks(range(len(GRID)))
        a_.set_xticklabels([f"{g:.2f}" for g in GRID], rotation=90, fontsize=7)
        a_.set_yticks(range(len(GRID)))
        a_.set_yticklabels([f"{g:.2f}" for g in GRID], fontsize=7)
        a_.set_xlabel("모순 임계값 th_con")
        a_.set_ylabel("근거 있음 임계값 th_ent")
        a_.set_title(ttl + "\n(전체 데이터 격자, 낙관적)", fontsize=10)
        i5 = GRID.index(0.5)
        a_.plot(i5, i5, "r*", ms=12, label="기본 (0.5, 0.5)")
        a_.legend(loc="lower left", fontsize=8)
        fig.colorbar(im, ax=a_, shrink=.85)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT_, "docs", "threshold_eval_heatmap.png"), dpi=150)
    plt.close(fig)

    # ---- 그림 2: 트레이드오프 ----
    fig, ax = plt.subplots(figsize=(8, 5.4))
    xs = [m["risky"] for m in full.values()]
    ys = [m["macro_f1"] for m in full.values()]
    ax.scatter(xs, ys, s=10, c="#b9c2cc", label="격자 점 (th_ent, th_con)")
    fr, bestf = [], -1.0
    for x, y in sorted(zip(xs, ys), key=lambda t: (t[0], -t[1])):
        if y > bestf:
            fr.append((x, y))
            bestf = y
    ax.plot(*zip(*fr), "-o", c="#1f6feb", ms=3, label="파레토 경계 (전체 데이터, 낙관적)")
    d0 = full[(0.5, 0.5)]
    ax.plot(d0["risky"], d0["macro_f1"], "r*", ms=14, label="기본 (0.5, 0.5)")
    for (name, _), mk in zip(crits.items(), ["s", "^", "D", "v", "P"]):
        m = res["전체333"]["중첩: " + name]
        ax.plot(m["risky"], m["macro_f1"], mk, c="#d97706", ms=8, mfc="none", mew=1.5, label="중첩 평가 · " + name)
    ax.set_xlabel("위험 오류 수 (근거 없는데 '근거 있음', 전체 333건)")
    ax.set_ylabel("macro-F1")
    ax.set_title("위험 오류 vs macro-F1  (파랑=탐색 곡선, 주황 빈 표식=중첩 평가)", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT_, "docs", "threshold_eval_tradeoff.png"), dpi=150)
    plt.close(fig)

    # ---- 문서 ----
    def row(name, m):
        base = name.startswith("BERT")
        da = "-" if base else f"{m['d_acc']:+.3f} [{m['d_acc_ci'][0]:+.3f}, {m['d_acc_ci'][1]:+.3f}]"
        df = "-" if base else f"{m['d_f1']:+.3f} [{m['d_f1_ci'][0]:+.3f}, {m['d_f1_ci'][1]:+.3f}]"
        lo, hi = m["d_f1_ci"]
        v = "-" if base else ("개선" if lo > 0 else "악화" if hi < 0 else "차이 불분명")
        return (f"| {name} | {m['acc']:.3f} | {m['macro_f1']:.3f} | {m['rec_ent']:.2f} | {m['rec_neu']:.2f} | {m['rec_con']:.2f} | "
                f"{m['risky']} ({m['pred_ent']}) | {m['missed_con']}/{m['n_con']} | {da} | {df} | {v} |")

    hdr = ["| 설정 | 정확도 | macro-F1 | recall 근거있음 | recall 판단불가 | recall 모순 | 위험 오류 | 놓친 모순 | Δacc [95%] | ΔF1 [95%] | 판정(ΔF1 기준) |",
           "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|"]
    md = ["# 클래스별 임계값 조정 평가", "",
          "재현: `python threshold_eval.py` (CPU, 수 초). 입력: `data/oof_cv_pred_model_develop.json`의 OOF `ent`/`con`(= 근거 3개 중 최대 확률, 소수 2자리). "
          "격자: 0.30~1.00(0.05 간격)+0.99, th_ent × th_con. 전체 격자 값은 `data/threshold_grid.csv`.", "",
          "판정: `best_ent ≥ th_ent` 또는 `best_con ≥ th_con` 인 쪽만 후보가 되고, 둘 다 아니면 판단 불가, 둘 다면 확률이 큰 쪽. "
          f"(0.5, 0.5)는 기존 `decide()`와 같은 규칙이며, OOF 확률이 소수 2자리라 기존 예측과 어긋나는 건수는 {mismatch}건이다.", "",
          "## 누수 방지 방식 (중첩 평가)", "",
          "- 바깥 fold = OOF를 만든 글 단위 5-fold. fold k의 임계값은 **나머지 4개 fold의 OOF 예측만으로** 고르고, 고른 임계값을 fold k에서 평가한 뒤 5개 fold 결과를 이어 붙였다. 임계값 선택 데이터와 평가 데이터는 글 단위로 분리된다.",
          "- 선택 기준: (A) macro-F1 최대, (B) macro-F1이 최대값에서 δ 이내인 점들 중 위험 오류 최소(δ=0.01/0.02/0.03/0.05).",
          "- **남는 누수 가능성**: 각 fold의 OOF 확률을 만든 모델은 다른 fold(= 바깥 평가 fold 포함)의 라벨로 학습됐다. 임계값 2개만 고르는 절차라 영향은 작다고 보지만 0은 아니다. "
          "또한 학습 설정(5 epoch 등)과 판정 규칙을 정할 때 이미 이 333건을 본 적이 있어, 절대 수치는 독립 테스트 성능이 아니다.",
          "- \"전체 데이터 격자\" 곡선과 그림의 파란 파레토 경계는 같은 데이터로 고르고 평가한 **탐색용이라 낙관적**이다. 성능 주장은 중첩 표만 근거로 한다.", ""]
    for sub in ["전체333", "라벨러일치243"]:
        md += [f"## 중첩 평가 결과 — {sub}", ""] + hdr + [row(n, m) for n, m in res[sub].items()] + [""]
    md += ["### 각 바깥 fold에서 선택된 (th_ent, th_con)", "", "| 기준 | fold0 | fold1 | fold2 | fold3 | fold4 |", "|---|---|---|---|---|---|"]
    for name, ch in chosen.items():
        md.append(f"| {name} | " + " | ".join(f"({a:.2f}, {b:.2f})" for a, b in ch) + " |")
    md += ["", "fold마다 선택값이 크게 다르면 그 선택은 불안정하다는 뜻이다.", "",
           "## 전체 데이터 격자 곡선 (탐색용, 낙관적)", "",
           "![히트맵](threshold_eval_heatmap.png)", "", "![트레이드오프](threshold_eval_tradeoff.png)", "",
           "위험 오류를 목표 이하로 줄이면서 얻을 수 있는 최대 macro-F1 (전체 데이터 격자, 낙관적):", "",
           "| 위험 오류 ≤ | 최대 macro-F1 | 그때 (th_ent, th_con) | 정확도 | recall 모순 | 놓친 모순 |", "|--:|--:|---|--:|--:|--:|"]
    for lim in [d0["risky"], 45, 40, 35, 30, 25, 20, 15, 10]:
        c = [k for k, m in full.items() if m["risky"] <= lim]
        if not c:
            continue
        k = max(c, key=lambda k: (full[k]["macro_f1"], -abs(k[0] - .5) - abs(k[1] - .5)))
        m = full[k]
        md.append(f"| {lim} | {m['macro_f1']:.3f} | ({k[0]:.2f}, {k[1]:.2f}) | {m['acc']:.3f} | {m['rec_con']:.2f} | {m['missed_con']}/{m['n_con']} |")
    md += ["", "## 해석 주의", "",
           "- 위험 오류 = 정답이 근거 있음이 아닌데 `근거 있음`으로 판정한 건수(정답이 판단 불가·모순인 경우 모두 포함). 괄호는 `근거 있음` 예측 총수.",
           "- 같은 OOF 확률에 임계값만 바꾸는 paired 비교라 학습 시드 흔들림(±0.03)의 영향은 작지만, 표본이 333건/글 204개라 부트스트랩 구간이 넓다. 구간이 0을 포함하면 \"차이 불분명\"이다.",
           "- 확률이 소수 2자리로 저장돼 있어 0.01 이하 단위의 임계값 차이는 의미가 없다.", ""]
    with open(os.path.join(ROOT_, "docs", "threshold_eval.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
