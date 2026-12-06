"""시연 영상 준비: 후보 문장을 실제 엔진에 돌려, 기대한 판정이 나온 문장으로 시연 글을 만들고 그 실행 결과를 저장한다.
  python -m webdemo.record                      # DEMO_ENGINE 에 따라 bert 또는 hybrid
저장: runtime/demo_cache_<엔진>.json, runtime/demo_post_<엔진>.txt
고른 문장은 잘 맞힌 예시일 뿐이라 정확도 수치로 말하면 안 된다. 판정값은 모델이 낸 그대로 저장한다."""
import argparse, json, os, sys
from datetime import datetime, timezone
from webdemo import app as webapp, replay

ROOT = webapp.ROOT


def pick(engine, candidates, want):
    """(고른 후보, 전체 실행 결과). 후보마다 실제로 판정해 expect 와 같은 것만 종류별 want 개까지 고른다."""
    rows, chosen, left = [], [], dict(want)
    for c in candidates:
        r = engine.verify_claim(c["text"])
        rows.append((c, r["v"]))
        if r["v"] == "stop":
            raise RuntimeError("안전장치가 판정을 중지했어요. python -m webdemo.admin status 로 확인해 주세요.")
        if r["v"] == c["expect"] and left.get(c["expect"], 0) > 0:
            left[c["expect"]] -= 1
            chosen.append(c)
    return chosen, rows


def record(engine, candidates, want, cache, post_path, title="체중 감량 주사 후기"):
    chosen, rows = pick(engine, candidates, want)
    if not chosen:
        raise RuntimeError("기대한 판정이 나온 문장이 없어요.")
    order = {c["text"]: i for i, c in enumerate(candidates)}
    post = "\n".join(c["text"] for c in sorted(chosen, key=lambda c: order[c["text"]]))
    body, claims, n_all = engine.verify_text(post)
    expect = {c["text"]: c["expect"] for c in chosen}
    wrong = [r for r in claims if expect.get(r["text"]) != r["v"]]
    if wrong or len(claims) != len(chosen):
        raise RuntimeError(f"글로 합쳐 다시 돌리니 결과가 달라졌어요(문장 {len(chosen)}개 -> 주장 {len(claims)}개, 불일치 {len(wrong)}개). 저장하지 않았어요.")
    response = {"title": title, "claims": claims, "source": "text", "text": body, "n_candidates": n_all, "truncated": False}
    meta = {"engine": engine.name, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "candidates_run": len(rows), "candidates_as_expected": sum(c["expect"] == v for c, v in rows)}
    replay.save(cache, post, response, meta)
    open(post_path, "w", encoding="utf-8").write(post)
    return rows, post, meta


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=os.path.join(ROOT, "webdemo", "demo_candidates.json"))
    ap.add_argument("--ent", type=int, default=2)
    ap.add_argument("--con", type=int, default=2)
    ap.add_argument("--neu", type=int, default=1)
    a = ap.parse_args()
    engine = webapp.default_factory()()
    os.makedirs(os.path.join(ROOT, "runtime"), exist_ok=True)
    cache = os.path.join(ROOT, "runtime", f"demo_cache_{engine.name}.json")
    post_path = os.path.join(ROOT, "runtime", f"demo_post_{engine.name}.txt")
    rows, post, meta = record(engine, json.load(open(a.candidates, encoding="utf-8")),
                              {"ent": a.ent, "con": a.con, "neu": a.neu}, cache, post_path)
    for c, v in rows:
        print("O" if c["expect"] == v else "X", f"기대 {c['expect']:4s} 결과 {v:4s}", c["text"])
    print(f"\n후보 {meta['candidates_run']}개 중 기대대로 {meta['candidates_as_expected']}개")
    print("시연 글:", post_path)
    print(post)
    print("저장:", cache, "-> 서버를 켤 때 DEMO_REPLAY 에 이 경로를 넣으세요.")


if __name__ == "__main__":
    main()
