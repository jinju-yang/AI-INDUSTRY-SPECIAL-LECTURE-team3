"""규칙 기반 해설 문구(LLM 미사용). 판정 + 근거 출처 + 숫자/단위 불일치가 보이면 그 사실을 언급한다."""
import re

UNIT = r"(?:mg|mcg|μg|kg/m2|kg/m²|kg|g|ml|mL|㎖|%|퍼센트|°C|℃|도|주|일|개월|달|병|세|회|시간|분|cm|개|번|배|년|명|원)"
NUM = re.compile(rf"(\d+(?:[.,]\d+)?)\s*({UNIT})?")


def numbers(text):
    """텍스트의 (숫자, 단위) 집합. 단위가 없으면 단위는 ''. 천단위 쉼표 제거."""
    out = set()
    for m in NUM.finditer(text or ""):
        n = m.group(1).replace(",", "")
        n = n.rstrip("0").rstrip(".") if "." in n else n
        out.add((n, (m.group(2) or "").replace("퍼센트", "%").replace("℃", "°C").replace("mL", "ml").replace("㎖", "ml")))
    return out


def fmt(n, u):
    return f"{n}{u}"


def number_diff(claim, evidence_texts):
    """주장에는 있고 근거(들)에는 없는 숫자(단위 포함)와, 같은 단위의 근거 숫자 후보를 돌려준다.
    반환: [(주장 표기, 근거 표기 또는 None), ...] (단위 있는 숫자 우선, 최대 2개)"""
    cn = numbers(claim)
    en = set().union(*[numbers(t) for t in evidence_texts]) if evidence_texts else set()
    en_plain = {n for n, _ in en}
    out = []
    for n, u in sorted(cn, key=lambda x: (x[1] == "", x[0])):
        if (n, u) in en or (u == "" and n in en_plain):
            continue
        if n in en_plain and u:          # 숫자는 같지만 단위가 다름
            alt = next(((e, eu) for e, eu in en if e == n and eu != u), None)
        else:
            alt = next(((e, eu) for e, eu in sorted(en) if u and eu == u), None)   # 같은 단위의 다른 숫자
        if u == "" and alt is None and len(n) < 2:
            continue                       # '1', '2' 같은 한 자리 번호/순서 표현은 무시
        out.append((fmt(n, u), fmt(*alt) if alt else None))
    return out[:2]


BOUND = re.compile(rf"(\d+(?:[.,]\d+)?\s*{UNIT}?)(?:을|를|이|가|은|는|의|도)?\s*(이상|이하|초과|미만)")


def bound_diff(claim, evidence_text):
    """같은 수치에 붙은 경계 표현이 다르면(예: 60kg 이상 vs 60kg 초과) (글 표기, 근거 표기) 반환."""
    norm = lambda s: re.sub(r"\s+", "", s)
    ev = {norm(m.group(1)): m.group(2) for m in BOUND.finditer(evidence_text or "")}
    for m in BOUND.finditer(claim or ""):
        k = norm(m.group(1))
        if k in ev and ev[k] != m.group(2):
            return f"{k} {m.group(2)}", f"{k} {ev[k]}"
    return None


def short_source(src):
    return re.sub(r"^\[근거\d+\]\s*", "", src or "").strip()


def make_why(v, claim, ev, conf):
    """v: ent|neu|con, ev: 판정에 쓴 근거가 첫 번째인 [{'n','s','t'}...]"""
    key = ev[0]
    src = short_source(key["s"])
    texts = [e["t"] for e in ev]
    if v == "ent":
        why = f"{key['n']}({src})의 내용과 일치해요."
    elif v == "con":
        diffs = number_diff(claim, [key["t"]])
        bd = bound_diff(claim, key["t"])
        if bd:
            why = f"{key['n']}({src})와 기준이 달라요. 글은 '{bd[0]}'인데 근거는 '{bd[1]}'예요."
        elif diffs:
            a, b = diffs[0]
            why = f"{key['n']}({src})와 수치가 달라요. 글은 '{a}'인데 근거에는 " + (f"'{b}'로 되어 있어요." if b else "해당 수치가 없어요.")
        else:
            why = f"{key['n']}({src})의 내용과 어긋난다고 판정했어요. 수치·조건·대상이 서로 다른지 근거를 확인해 보세요."
    else:
        why = f"찾은 근거 3개로는 이 주장을 확인하거나 반박할 수 없어요. 가장 가까운 근거는 {key['n']}({src})예요."
        diffs = number_diff(claim, texts)
        if diffs:
            why += f" 글의 '{diffs[0][0]}'은(는) 근거에서 찾지 못했어요."
    if conf < 0.7 and v != "neu":
        why += " 확신도가 낮으니 참고만 해 주세요."
    return why
