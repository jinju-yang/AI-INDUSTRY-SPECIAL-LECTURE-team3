"""apply_review.py / run_all.py 테스트 (CPU, 작은 랜덤 BERT).  python tests/test_review_and_run_all.py"""
import csv, json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
from apply_review import apply_review, parse_memo, COL_ID, COL_CUR, COL_MEMO

ENV = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONUTF8="1")


def test_parse_memo():
    assert parse_memo("") == ("empty", None) and parse_memo("   ") == ("empty", None)
    assert parse_memo("유지 (원 라벨이 맞음)") == ("keep", None)
    assert parse_memo("판단 불가") == ("change", "판단 불가")
    assert parse_memo("변경: 근거와 모순 (수치가 다름)") == ("change", "근거와 모순")
    assert parse_memo("변경→근거 있음") == ("change", "근거 있음")
    assert parse_memo("-> 근거 있음, 이유...") == ("change", "근거 있음")
    assert parse_memo("애매함. 근거 있음 같기도")[0] == "unparsed"     # 라벨로 시작하지 않으면 반영하지 않는다
    assert parse_memo("모순으로 변경최대용량 15mg") == ("change", "근거와 모순")      # 실제 재검토 CSV 의 줄임·붙여쓰기 표기
    assert parse_memo("판단불가로 변경위치 모름") == ("change", "판단 불가")
    assert parse_memo("근거있음으로 변경") == ("change", "근거 있음")


def _review(td, memos, cur=None):
    claims = json.load(open("data/team_claims_v7.json", encoding="utf-8"))
    path = os.path.join(td, "review.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([COL_ID, COL_CUR, COL_MEMO])
        for cid, m in memos.items():
            c = next((x for x in claims if x["id"] == cid), None)       # 없는 ID(C999)도 허용
            w.writerow([cid, (cur or {}).get(cid, c["final"] if c else ""), m])
    return path, {c["id"]: c for c in claims}


def test_apply_review_empty_is_identity_and_original_untouched():
    with tempfile.TemporaryDirectory() as td:
        orig_bytes = open("data/team_claims_v7.json", "rb").read()
        path, by = _review(td, {"C001": "", "C002": ""})
        claims, log, st = apply_review(path, "data/team_claims_v7.json", f"{td}/o.json", f"{td}/l.csv")
        assert st["empty"] == 2 and st["changed"] == 0 and log == []
        assert [c["final"] for c in claims] == [c["final"] for c in by.values()]
        assert open("data/team_claims_v7.json", "rb").read() == orig_bytes
        assert open(f"{td}/l.csv", encoding="utf-8-sig").read().splitlines() == ["ID,변경 전,변경 후,동작,메모,경고"]


def test_apply_review_changes_logged():
    with tempfile.TemporaryDirectory() as td:
        claims = json.load(open("data/team_claims_v7.json", encoding="utf-8"))
        ent = next(c for c in claims if c["final"] == "근거 있음")
        neu = next(c for c in claims if c["final"] == "판단 불가")
        keep = next(c for c in claims if c["final"] == "근거와 모순")
        path, _ = _review(td, {ent["id"]: "판단 불가 (근거에 수치 없음)", neu["id"]: "근거와 모순", keep["id"]: "유지", "C999": "근거 있음"})
        out, log, st = apply_review(path, "data/team_claims_v7.json", f"{td}/o.json", f"{td}/l.csv")
        got = {c["id"]: c for c in out}
        assert got[ent["id"]]["final"] == "판단 불가" and got[ent["id"]]["review_prev"] == "근거 있음"
        assert got[keep["id"]]["final"] == "근거와 모순"
        assert st["changed"] == 2 and st["keep"] == 1 and st["unknown_id"] == 1
        rows = list(csv.DictReader(open(f"{td}/l.csv", encoding="utf-8-sig")))
        ch = {r["ID"]: r for r in rows if r["동작"] == "change"}
        assert ch[ent["id"]]["변경 전"] == "근거 있음" and ch[ent["id"]]["변경 후"] == "판단 불가"
        if not neu["ev"]:       # 근거 ID 없이 근거있음/모순으로 바꾸면 경고
            assert "ev" in ch[neu["id"]]["경고"]
        assert any(r["ID"] == "C999" for r in rows)


def test_run_all_end_to_end_tiny():
    from tiny_model import make_tiny_init
    with tempfile.TemporaryDirectory() as td:
        init = make_tiny_init(td)
        path, _ = _review(td, {"C001": "", "C002": ""})
        cmd = [sys.executable, "run_all.py", "--review", path, "--init", init, "--seeds", "1", "2", "--epochs", "1", "--max-len", "64",
               "--out-labels", f"{td}/lab.json", "--log", f"{td}/log.csv", "--results-dir", f"{td}/res",
               "--out-csv", f"{td}/r.csv", "--out-md", f"{td}/r.md"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=ENV)
        assert r.returncode == 0, r.stdout[-600:] + r.stderr[-800:]
        rows = list(csv.DictReader(open(f"{td}/r.csv", encoding="utf-8-sig")))
        assert {(x["subset"], x["seed"]) for x in rows} >= {("전체", "1"), ("전체", "2"), ("전체", "mean"), ("전체", "std"), ("일치", "mean")}
        oof = json.load(open(f"{td}/res/oof_seed1.json", encoding="utf-8"))
        assert len(oof) == 333 and {"id", "final", "pred", "ent", "con", "fold", "agree"} <= set(oof[0])
        assert "차이 불분명" in open(f"{td}/r.md", encoding="utf-8").read() or "후보" in open(f"{td}/r.md", encoding="utf-8").read()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                fails += 1
                print("FAIL", name, type(e).__name__, str(e)[:800])
    sys.exit(1 if fails else 0)
