"""라벨 재검토 반영 -> 도메인 학습 Multi-seed(기본 5시드) 글 단위 GroupKFold(5) OOF 평가 -> 평균±표준편차.

  # 1) 드라이런(학습 없음, CPU): 재검토 반영·fold 분할·학습 쌍 수·설정만 점검. 결과는 out/dry_run/ 아래에만 쓴다.
  python run_all.py --dry-run

  # 2) 실제 실행(GPU 필요, Colab 권장). 재검토 CSV 에 결과가 채워진 뒤:
  python run_all.py --review docs/label_review_candidates.csv --init out/klue_model
  python run_all.py --seeds 42 123 777 2026 3407 --th-ent 0.5 --th-con 0.5

출력: data/run_all_results.csv(시드별+평균/표준편차), docs/run_all_results.md, results/run_all/oof_seed<s>.json (cv_pred.json 과 같은 필드, 확률은 소수 4자리),
      data/team_claims_v7_reviewed.json + data/label_changes.csv (apply_review.py 산출물)
학습 설정은 기존 baseline 과 같다: 5 epoch, lr 2e-5, bs 16, max_len 192, warmup 10%, wd 0.01 (domain_train.DEFAULT).
표준편차는 시드 간 표본표준편차(ddof=1).
"""
import argparse, csv, json, os, sys
from collections import Counter
import numpy as np
from apply_review import apply_review
from domain_train import DEFAULT, KO, build_pairs, load_labels, train_model, Scorer
from eval_utils import metrics, L

REF = dict(acc=(0.6529, 0.0110), macro_f1=(0.5540, 0.0178), name="기존 baseline Multi-seed(v7 라벨, 5시드; docs/model_development_report.md)")
NOISE = 0.03     # 데이터 333개: 단일 조건 간 차이가 이 안쪽이면 '차이 불분명'
KEYS = ["acc", "macro_f1", "rec_ent", "rec_neu", "rec_con", "risky", "missed_con"]


def fold_splits(claims, n=5):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n).split(claims, groups=[c["url"] for c in claims]))


def run_seed(seed, claims, corpus, R, a, th):
    from verify_pipeline import decide_thresholds
    import torch
    oof = [None] * len(claims)
    for f, (tr, te) in enumerate(fold_splits(claims)):
        pairs, _ = build_pairs([claims[i] for i in tr], corpus, R)
        model, tok = train_model(pairs, a.init, seed=seed, ckpt_dir="out/_run_all_ckpt", epochs=a.epochs, lr=a.lr, bs=a.bs,
                                 max_len=a.max_len, warmup=a.warmup, wd=a.wd)
        sc = Scorer(model, tok, a.max_len)
        for i in te:
            c = claims[i]
            hits = R.search(c["claim"], 3)
            P = sc.proba_batch([corpus[j]["text"] for j, _ in hits], c["claim"])
            be, bc = float(P[:, 0].max()), float(P[:, 2].max())
            oof[i] = dict(id=c["id"], claim=c["claim"], final=c["final"], agree=bool(c.get("agree")), fold=f,
                          pred=decide_thresholds(be, bc, *th), ent=round(be, 4), con=round(bc, 4),
                          top=[j for j, _ in hits], ev=c["ev"])
        print(f"  seed {seed} fold {f} 완료: 학습 쌍 {len(pairs)}, 평가 주장 {len(te)}", flush=True)
        del model, sc
        torch.cuda.empty_cache()
    return oof


def summarize(oof):
    out = {}
    for name, sel in (("전체", lambda o: True), ("일치", lambda o: o["agree"])):
        rows = [o for o in oof if sel(o)]
        out[name] = metrics([o["final"] for o in rows], [o["pred"] for o in rows]) if rows else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default="docs/label_review_candidates.csv")
    ap.add_argument("--labels", default="data/team_claims_v7.json", help="원본 라벨(수정하지 않음)")
    ap.add_argument("--out-labels", default="data/team_claims_v7_reviewed.json")
    ap.add_argument("--log", default="data/label_changes.csv")
    ap.add_argument("--corpus", default="data/corpus_team.json")
    ap.add_argument("--init", default="out/klue_model")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777, 2026, 3407])
    ap.add_argument("--th-ent", type=float, default=0.5)
    ap.add_argument("--th-con", type=float, default=0.5)
    ap.add_argument("--results-dir", default="results/run_all")
    ap.add_argument("--out-csv", default="data/run_all_results.csv")
    ap.add_argument("--out-md", default="docs/run_all_results.md")
    for k, v in DEFAULT.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--dry-run", action="store_true", help="학습 없이 점검만. 산출물은 out/dry_run/ 에 쓴다")
    a = ap.parse_args()

    if a.dry_run:                                    # 실제 산출물 경로를 건드리지 않는다
        d = "out/dry_run"
        a.out_labels, a.log = f"{d}/labels_reviewed.json", f"{d}/label_changes.csv"
        a.out_csv, a.out_md, a.results_dir = f"{d}/run_all_results.csv", f"{d}/run_all_results.md", f"{d}/results"
    os.makedirs(os.path.dirname(a.out_labels) or ".", exist_ok=True)

    # 1) 재검토 반영
    if os.path.exists(a.review):
        _, _, st = apply_review(a.review, a.labels, a.out_labels, a.log)
        print(f"[1] 재검토 반영: 행 {st['rows']} / 미기입 {st['empty']} / 유지 {st['keep']} / 변경 {st['changed']} / "
              f"해석 못함 {st['unparsed']} -> {a.out_labels}")
        labels_path = a.out_labels
    else:
        print(f"[1] 재검토 CSV 없음({a.review}) -> 원본 라벨 사용")
        labels_path = a.labels
    claims = load_labels(labels_path)
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    print(f"    라벨 {len(claims)}개 {dict(Counter(c['final'] for c in claims))}, 글 {len({c['url'] for c in claims})}개, 일치 {sum(bool(c.get('agree')) for c in claims)}개")

    # 2) fold 분할 / 학습 쌍 점검
    from factcheck import Retriever
    R = Retriever(corpus)
    splits = fold_splits(claims)
    leak = [f for f, (tr, te) in enumerate(splits) if {claims[i]["url"] for i in tr} & {claims[i]["url"] for i in te}]
    print(f"[2] GroupKFold(5): 글 단위 분리 {'OK' if not leak else 'FAIL fold ' + str(leak)}")
    for f, (tr, te) in enumerate(splits):
        pairs, sk = build_pairs([claims[i] for i in tr], corpus, R)
        print(f"    fold {f}: 학습 주장 {len(tr)} -> 쌍 {len(pairs)} (제외 {len(sk)}) / 평가 주장 {len(te)} {dict(Counter(claims[i]['final'] for i in te))}")
    th = (a.th_ent, a.th_con)
    print(f"[3] 설정: seeds {a.seeds}, epochs {a.epochs}, lr {a.lr}, bs {a.bs}, max_len {a.max_len}, 임계값 {th}, init {a.init}")
    have_init = os.path.isdir(a.init)
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False
    print(f"    1단계 모델 폴더 {'있음' if have_init else '없음'}, GPU {'있음' if gpu else '없음'}")
    if a.dry_run:
        print("[dry-run] 학습·평가 생략. 실제 실행은 GPU(Colab)에서 --dry-run 없이.")
        return
    if not have_init:
        sys.exit(f"1단계 모델 폴더 '{a.init}' 없음. `python finetune_nli.py klue` 로 먼저 만드세요.")
    if not gpu:
        print("경고: GPU 없음 — 5시드×5fold 학습은 CPU에서 매우 오래 걸립니다(Colab T4 권장).")

    # 4) Multi-seed
    os.makedirs(a.results_dir, exist_ok=True)
    per_seed = []
    for s in a.seeds:
        print(f"== seed {s}")
        oof = run_seed(s, claims, corpus, R, a, th)
        json.dump(oof, open(os.path.join(a.results_dir, f"oof_seed{s}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        per_seed.append(summarize(oof))
        m = per_seed[-1]["전체"]
        print(f"   acc {m['acc']:.4f} macroF1 {m['macro_f1']:.4f} 위험오류 {m['risky']} 놓친모순 {m['missed_con']}/{m['n_con']}")

    with open(a.out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "seed"] + KEYS)
        for sub in ("전체", "일치"):
            for s, r in zip(a.seeds, per_seed):
                w.writerow([sub, s] + [round(r[sub][k], 4) if isinstance(r[sub][k], float) else r[sub][k] for k in KEYS])
            arr = {k: np.array([r[sub][k] for r in per_seed], float) for k in KEYS}
            w.writerow([sub, "mean"] + [round(arr[k].mean(), 4) for k in KEYS])
            w.writerow([sub, "std"] + [round(arr[k].std(ddof=1), 4) if len(arr[k]) > 1 else "" for k in KEYS])

    md = ["# 재검토 라벨 반영 후 Multi-seed 결과", "",
          f"- 라벨: `{labels_path}` ({len(claims)}개 {dict(Counter(c['final'] for c in claims))}), 재검토 변경 로그: `{a.log}`",
          f"- 시드 {a.seeds}, 글 단위 GroupKFold(5) OOF, 임계값 th_ent={a.th_ent}/th_con={a.th_con}, epochs {a.epochs}, lr {a.lr}, bs {a.bs}, max_len {a.max_len}",
          "- 표준편차는 시드 간 표본표준편차(ddof=1)", "",
          "| 대상 | 정확도 | macro-F1 | recall 근거있음 | recall 판단불가 | recall 모순 | 위험 오류 | 놓친 모순 |", "|---|---|---|---|---|---|---|---|"]
    for sub, nm in (("전체", "전체"), ("일치", "라벨러 일치")):
        arr = {k: np.array([r[sub][k] for r in per_seed], float) for k in KEYS}
        ms = lambda k, d=3: f"{arr[k].mean():.{d}f}±{arr[k].std(ddof=1) if len(arr[k]) > 1 else 0:.{d}f}"
        md.append(f"| {nm} (n={per_seed[0][sub]['n']}) | {ms('acc', 4)} | {ms('macro_f1', 4)} | {ms('rec_ent', 2)} | {ms('rec_neu', 2)} | {ms('rec_con', 2)} | {ms('risky', 1)} | {ms('missed_con', 1)} |")
    arr = {k: np.array([r["전체"][k] for r in per_seed], float) for k in ("acc", "macro_f1")}
    md += ["", f"## 기존 baseline 과의 비교 (참고)", "", f"기준: {REF['name']}: acc {REF['acc'][0]}±{REF['acc'][1]}, macro-F1 {REF['macro_f1'][0]}±{REF['macro_f1'][1]}.", ""]
    for k, nm in (("acc", "정확도"), ("macro_f1", "macro-F1")):
        d = arr[k].mean() - REF[k][0]
        v = "차이 불분명(±0.03 이내)" if abs(d) <= NOISE else ("개선 후보" if d > 0 else "악화 후보")
        md.append(f"- {nm}: Δ{d:+.4f} → **{v}**")
    md += ["", "주의: 재검토로 **라벨(정답)이 바뀌었으므로 평가 기준 자체가 달라진다.** 위 비교는 같은 정답에 대한 모델 개선이 아니며, 이 데이터 크기에서는 단일 조건 간 ±0.03 이내 차이를 개선으로 해석하지 않는다.", ""]
    open(a.out_md, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
