"""글에서 검증할 주장 문장 고르기. 두 판정 엔진(bert, hybrid)이 같이 쓴다. (torch 불필요)"""
import re
from webdemo.split import extract_claims_by_line

MAX_CLAIMS = 12


def normalize_text(text):
    """공백을 정리해 문장이 원문의 부분 문자열로 남게 한다(화면의 '원문에서 보기'용)."""
    return re.sub(r"[ \t ]+", " ", re.sub(r"\r\n?", "\n", text or "")).strip()


def candidate_claims(text):
    """정규화한 글에서 주장 후보를 문서 순서로 돌려준다. 중복과 질문·소제목은 뺀다."""
    seen, uniq = set(), []
    for c in extract_claims_by_line(text):             # 줄바꿈도 문장 경계로 본다(webdemo/split.py)
        if c.rstrip().endswith(("?", "？")):            # 질문·소제목('…무엇이 다를까?')은 사실 주장이 아니라 제외
            continue
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq
