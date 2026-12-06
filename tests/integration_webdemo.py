"""모델 통합 테스트: v8 라벨의 주장을 실제 /api/verify(실제 모델)에 넣어 판정을 정답·Colab OOF 와 비교한다.

  python tests/integration_webdemo.py [--n 333] [--review docs/label_review_candidates_재검토완료.csv] [--pred pred_v8.json]

- 라벨: data/team_claims_v7.json + 재검토 CSV(apply_review) -> v8 라벨 (out/team_claims_v8.json)
- 최종 모델(models/final_model)은 이 333개 전체로 학습했으므로 '정답과 대체로 맞아야' 정상이다. 일반화 성능이 아니다(그건 OOF).
- 정확도가 비정상적으로 낮으면 라벨 순서 매핑(0=근거있음, 1=판단불가, 2=모순)부터 의심한다.
- 주장 하나를 text 로 보내므로, 규칙 기반 주장 선택(extract_claims)이 그 문장을 버리면 '추출 안 됨'으로 센다.
"""
import argparse, difflib, json, os, subprocess, sys, time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
KO = {"ent": "근거 있음", "neu": "판단 불가", "con": "근거와 모순"}
IDX = ["근거 있음", "판단 불가", "근거와 모순"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=333)
    ap.add_argument("--review", default="docs/label_review_candidates_재검토완료.csv")
    ap.add_argument("--pred", default="pred_v8.json")
    ap.add_argument("--out", default="out/integration_webdemo.json")
    a = ap.parse_args()
    if not os.path.isdir("models/final_model"):
        sys.exit("models/final_model 없음 — final_model.zip 을 풀어 두세요.")
    subprocess.run([sys.executable, "apply_review.py", "--review", a.review, "--labels", "data/team_claims_v7.json",
                    "--out", "out/team_claims_v8.json", "--log", "out/label_changes_v8.csv"], check=True, capture_output=True)
    claims = json.load(open("out/team_claims_v8.json", encoding="utf-8"))
    print("v8 라벨 분포:", dict(Counter(c["final"] for c in claims)))
    oof = json.load(open(a.pred, encoding="utf-8"))["42"]["pred"] if os.path.exists(a.pred) else None
    if oof:
        acc = sum(IDX[p] == c["final"] for p, c in zip(oof, claims)) / len(claims)
        print(f"정렬 확인: pred_v8[42] OOF 정확도 {acc:.3f} (보고서 0.691 이면 순서 일치)")

    from fastapi.testclient import TestClient
    from webdemo.app import app
    rows, t0 = [], time.time()
    with TestClient(app) as cl:
        assert cl.get("/api/health").json()["ok"], cl.get("/api/health").json()
        for i, c in enumerate(claims[: a.n]):
            r = cl.post("/api/verify", json={"text": c["claim"]})
            assert r.status_code == 200, (c["id"], r.status_code, r.text[:200])
            cs = r.json()["claims"]
            best = max(cs, key=lambda x: difflib.SequenceMatcher(None, x["text"], c["claim"].strip()).ratio(), default=None)
            ok = best is not None and difflib.SequenceMatcher(None, best["text"], c["claim"].strip()).ratio() >= 0.8
            rows.append(dict(id=c["id"], gold=c["final"], agree=bool(c.get("agree")), extracted=ok, n_ret=len(cs),
                             pred=KO[best["v"]] if ok else None, conf=best["conf"] if ok else None,
                             oof=IDX[oof[i]] if oof else None))
    print(f"{len(rows)}건 {time.time() - t0:.0f}초")

    ex = [r for r in rows if r["extracted"]]
    print(f"주장으로 추출됨: {len(ex)}/{len(rows)} ({len(ex) / len(rows):.1%}); 추출 안 된 정답 분포 {dict(Counter(r['gold'] for r in rows if not r['extracted']))}")
    acc = sum(r["pred"] == r["gold"] for r in ex) / len(ex)
    print(f"최종 모델 vs v8 정답 (추출된 {len(ex)}건): 정확도 {acc:.3f}  [학습에 쓴 데이터라 높은 게 정상]")
    for g in IDX:
        sub = [r for r in ex if r["gold"] == g]
        if sub:
            print(f"  정답 {g}: {sum(r['pred'] == g for r in sub)}/{len(sub)} 맞힘, 예측 분포 {dict(Counter(r['pred'] for r in sub))}")
    if oof:
        both = [r for r in ex]
        print(f"OOF(seed42, 일반화 추정) vs 최종 모델 예측 일치: {sum(r['pred'] == r['oof'] for r in both)}/{len(both)}; "
              f"OOF 정확도(같은 {len(both)}건) {sum(r['oof'] == r['gold'] for r in both) / len(both):.3f}")
    risky = sum(1 for r in ex if r["pred"] == "근거 있음" and r["gold"] != "근거 있음")
    print("정답이 근거 있음이 아닌데 근거 있음으로 판정:", risky)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
