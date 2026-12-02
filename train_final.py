"""최종 모델 학습: 라벨 파일 전체로 도메인 학습 후 models/final 에 저장. (GPU 권장 — Colab T4 기준 수 분)

  python train_final.py                                   # 기본: data/team_claims_v7.json 333개
  python train_final.py --labels data/team_claims_v7_reviewed.json --out models/final
  python train_final.py --init out/klue_model --seed 42

라벨이 바뀌면(예: apply_review.py 결과) --labels 만 바꿔 다시 실행하면 된다.
1단계 모델(--init, 기본 out/klue_model)이 없으면 먼저 `python finetune_nli.py klue` 로 만든다(Colab GPU).
라벨 파일 형식: JSON(team_claims_v7.json 과 같은 필드: id, claim, final, ev, url) 또는 CSV(id,claim,final,ev,url).
"""
import argparse, datetime, hashlib, json, os, sys
from collections import Counter
from domain_train import DEFAULT, KO, build_pairs, load_labels, train_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="data/team_claims_v7.json", help="라벨 파일(JSON/CSV)")
    ap.add_argument("--corpus", default="data/corpus_team.json", help="근거 코퍼스 JSON")
    ap.add_argument("--init", default="out/klue_model", help="1단계(KLUE-NLI) 모델 폴더")
    ap.add_argument("--out", default="models/final", help="저장 폴더")
    ap.add_argument("--seed", type=int, default=42)
    for k, v in DEFAULT.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--dry-run", action="store_true", help="쌍 생성·설정 점검만 하고 학습하지 않음")
    a = ap.parse_args()

    claims = load_labels(a.labels)
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    from factcheck import Retriever
    pairs, skipped = build_pairs(claims, corpus, Retriever(corpus))
    cnt = Counter(c["final"] for c in claims)
    print(f"라벨 {len(claims)}개 {dict(cnt)} -> 학습 쌍 {len(pairs)}개 (쌍 라벨 분포 {dict(Counter(KO[l] for _, _, l in pairs))})")
    if not os.path.isdir(a.init):
        msg = f"1단계 모델 폴더 '{a.init}' 없음. 먼저 `python finetune_nli.py klue` (Colab GPU) 로 만들거나 --init 으로 지정하세요."
        if a.dry_run:
            print("[dry-run] " + msg)
        else:
            sys.exit(msg)
    if a.dry_run:
        print("[dry-run] 학습 생략")
        return

    train_model(pairs, a.init, seed=a.seed, out_dir=a.out, epochs=a.epochs, lr=a.lr, bs=a.bs, max_len=a.max_len,
                warmup=a.warmup, wd=a.wd)
    meta = dict(labels_file=a.labels, labels_sha256=hashlib.sha256(open(a.labels, "rb").read()).hexdigest(),
                n_claims=len(claims), label_counts=dict(cnt), n_pairs=len(pairs), skipped_no_evidence=skipped,
                corpus=a.corpus, init=a.init, seed=a.seed, epochs=a.epochs, lr=a.lr, bs=a.bs, max_len=a.max_len,
                warmup=a.warmup, wd=a.wd, trained_at=datetime.datetime.now().isoformat(timespec="seconds"))
    json.dump(meta, open(os.path.join(a.out, "train_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장 완료:", a.out)


if __name__ == "__main__":
    main()
