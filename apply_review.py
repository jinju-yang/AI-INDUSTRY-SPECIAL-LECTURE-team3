"""라벨 재검토 결과를 최종 라벨에 반영한다.

  python apply_review.py                                   # 기본 경로
  python apply_review.py --review docs/label_review_candidates.csv --labels data/team_claims_v7.json \
                         --out data/team_claims_v7_reviewed.json --log data/label_changes.csv

- 입력: 재검토 CSV 의 '재검토 결과/메모' 열. 값이 비어 있으면 기존 라벨 유지.
    '유지' 로 시작하면 유지, '근거 있음' / '판단 불가' / '근거와 모순' 으로 시작하면(앞의 '변경', ':', '->', '→' 허용) 그 라벨로 변경.
    그 밖의 문구(예: 라벨 없이 메모만 적은 경우, 여러 라벨이 앞에 섞인 경우)는 반영하지 않고 '해석 못함' 으로 표시한다.
- 원본 라벨 파일과 CSV 는 수정하지 않는다. 반영본은 --out 에 새 JSON 으로 쓰고 같은 스키마를 유지한다.
- 변경 로그(--log)에 ID, 변경 전/후 라벨, 사유 메모, 경고를 남긴다. 변경된 행이 없어도 헤더만 있는 로그 파일을 쓴다.
- 경고: 근거있음/모순으로 바꿨는데 정답 근거(ev)가 비어 있으면 학습 쌍을 만들 수 없다 → 근거 ID 를 채워야 한다.
"""
import argparse, csv, json, os, re, sys

KO = ["근거 있음", "판단 불가", "근거와 모순"]
COL_ID, COL_CUR, COL_MEMO = "ID", "현재 최종라벨", "재검토 결과/메모 (유지/변경+이유)"
PREFIX = re.compile(r"^(?:변경\s*)?[:：→>\-=\s]*")


ALIASES = [("근거와 모순", KO[2]), ("근거와모순", KO[2]), ("모순", KO[2]), ("근거 있음", KO[0]), ("근거있음", KO[0]),
           ("판단 불가", KO[1]), ("판단불가", KO[1])]       # 긴 표기를 먼저 검사한다


def parse_memo(memo):
    """-> (동작, 새 라벨 또는 None). 동작: 'empty' | 'keep' | 'change' | 'unparsed'"""
    m = (memo or "").strip()
    if not m:
        return "empty", None
    if m.startswith("유지"):
        return "keep", None
    rest = PREFIX.sub("", m, count=1).lstrip("[('\" ")
    for alias, k in ALIASES:            # '판단불가로 변경…', '모순으로 변경…' 같은 줄임·붙여쓰기도 인식
        if rest.startswith(alias):
            return "change", k
    return "unparsed", None


def apply_review(review_csv, labels_path, out_path, log_path):
    claims = json.load(open(labels_path, encoding="utf-8"))
    by_id = {c["id"]: c for c in claims}
    raw = open(review_csv, "rb").read()
    try:                                   # 엑셀에서 저장한 CSV 는 cp949 인 경우가 많다
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp949")
    rows = list(csv.DictReader(text.splitlines()))
    for col in (COL_ID, COL_CUR, COL_MEMO):
        if rows and col not in rows[0]:
            sys.exit(f"재검토 CSV 에 '{col}' 열이 없음: {list(rows[0])}")
    log, stats = [], dict(rows=len(rows), empty=0, keep=0, changed=0, same=0, unparsed=0, unknown_id=0, stale=0)
    for r in rows:
        cid, memo = r[COL_ID].strip(), r[COL_MEMO]
        act, new = parse_memo(memo)
        if cid not in by_id:
            stats["unknown_id"] += 1
            log.append([cid, "", "", act, memo.strip(), "라벨 파일에 없는 ID"])
            continue
        c = by_id[cid]
        warn = []
        if r[COL_CUR].strip() and r[COL_CUR].strip() != c["final"]:
            stats["stale"] += 1
            warn.append(f"CSV의 현재 라벨({r[COL_CUR].strip()})이 라벨 파일({c['final']})과 다름 — 라벨 파일 기준으로 처리")
        if act == "unparsed":
            log.append([cid, c["final"], c["final"], "unparsed", memo.strip(), "해석 못함: 메모가 라벨/유지로 시작하지 않아 반영 안 함"])
            continue
        if act != "change":
            if act != "empty":
                log.append([cid, c["final"], c["final"], act, memo.strip(), "; ".join(warn)])
            continue
        if new == c["final"]:
            stats["same"] += 1
            log.append([cid, c["final"], new, "same", memo.strip(), "; ".join(warn + ["이미 같은 라벨"])])
            continue
        if new != "판단 불가" and not c["ev"]:
            warn.append("정답 근거(ev)가 비어 있음 → 학습 쌍을 못 만들어 학습에서 제외됨. ev 를 채워야 함")
        old, c["final"] = c["final"], new
        c["review_prev"] = old                      # 추적용 필드(학습 코드는 무시)
        stats["changed"] += 1
        log.append([cid, old, new, "change", memo.strip(), "; ".join(warn)])
    acts = [parse_memo(r[COL_MEMO])[0] for r in rows]   # 동작별 행 수(미기입/유지/해석 못함)
    stats.update(empty=acts.count("empty"), keep=acts.count("keep"), unparsed=acts.count("unparsed"))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(claims, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(log_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "변경 전", "변경 후", "동작", "메모", "경고"])
        w.writerows(log)
    return claims, log, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default="docs/label_review_candidates.csv")
    ap.add_argument("--labels", default="data/team_claims_v7.json")
    ap.add_argument("--out", default="data/team_claims_v7_reviewed.json")
    ap.add_argument("--log", default="data/label_changes.csv")
    a = ap.parse_args()
    for p in (a.out, a.log):
        if os.path.abspath(p) in (os.path.abspath(a.labels), os.path.abspath(a.review)):
            sys.exit("출력 경로가 입력 파일과 같음: 원본을 덮어쓰지 않습니다.")
    claims, log, s = apply_review(a.review, a.labels, a.out, a.log)
    print(f"재검토 행 {s['rows']}: 미기입 {s['empty']} / 유지 {s['keep']} / 변경 {s['changed']} / 이미 같은 라벨 {s['same']} / "
          f"해석 못함 {s['unparsed']} / 없는 ID {s['unknown_id']} / CSV 라벨 불일치 {s['stale']}")
    from collections import Counter
    print("반영 후 라벨 분포:", dict(Counter(c["final"] for c in claims)))
    for row in log:
        if row[3] in ("change", "unparsed") or row[5]:
            print(" ", row[0], f"{row[1]} -> {row[2]}" if row[3] == "change" else row[3], "|", row[5])
    print("저장:", a.out, a.log)


if __name__ == "__main__":
    main()
