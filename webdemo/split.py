"""줄바꿈을 고려한 본문 나누기.

블로그 본문은 마침표 없는 줄이 흔하다(실제 글 30곳, 2,566줄 중 약 43%). 두 가지가 섞여 있다.
  - 화면 폭에 맞춰 문장 중간에서 끊은 줄: "탈수는 심하면 급성 신장" + "손상을 유발할 수 있어"   -> 이어 붙여야 한다
  - 그 자체로 끝난 줄: "체중 기준: 60kg 이상", 소제목, 글머리표                          -> 다음 줄과 나눠야 한다
그래서 기본은 이어 붙이고, 확실히 끝난 곳에서만 끊는다: 빈 줄, 글머리표나 "항목: 값" 줄이 시작될 때,
문장부호나 종결어미(~다/~요/~죠)로 끝난 줄, "항목: 값" 줄의 끝, 서술어·숫자가 없는 짧은 소제목.
줄 끝이 조사·연결어미·관형형·쉼표면 위 조건과 상관없이 잇는다. 소제목 같은 조각은 주장 후보에서 뺀다.
"""
import re
from factcheck import _kiwi, extract_claims

BULLET = re.compile(r"^\s*(?:[·•‣▶▷■□●○◆◇★☆✔✅▪※\-–—*]|\d{1,2}[.)](?=\s)|[①-⑳])")
SENT_END = (".", "?", "!", "。", "…", "？", "！")
CLOSERS = ")]}\"'”’」』》> "
LABEL = re.compile(r"^\s*[^:：]{1,15}[:：]\s+\S")          # "체중 기준: 60kg 이상" (시각 9:30 은 해당 안 됨)
FINAL_CHARS = "다요죠"
CONT_TAGS = {"EC", "ETM", "MAJ", "MM", "XPN"}          # 조사(J*)는 따로 검사
PRED_TAGS = {"VV", "VA", "VX", "VCP", "VCN", "XSV", "XSA", "EF"}
HEADING_MAX = 20


def _base(tag):
    return tag.split("-")[0]


def continues(line):
    """이 줄이 문장 중간에서 끊겨 다음 줄과 이어지는가."""
    s = line.rstrip()
    if not s or s.rstrip(CLOSERS).endswith(SENT_END):
        return False
    if s.endswith((",", ":", "：", "/")):
        return True
    toks = _kiwi.tokenize(s)
    if not toks:
        return False
    last = toks[-1]
    tag = _base(last.tag)
    if tag.startswith("J") or tag in CONT_TAGS:
        return True
    if last.form == "때":
        return True
    if tag == "NNB" and last.form in ("수", "것", "뿐"):    # "…할 수 / 있어요"
        return True
    return False


def ends_sentence(line):
    """문장부호 또는 종결어미(~다/~요/~죠)로 끝난 줄인가."""
    core = line.rstrip().rstrip(CLOSERS)
    if not core:
        return False
    if core.endswith(SENT_END):
        return True
    if core[-1] not in FINAL_CHARS:
        return False
    toks = _kiwi.tokenize(core)
    return bool(toks) and _base(toks[-1].tag) == "EF"


def split_blocks(text):
    """본문 -> 서로 이어 읽어야 하는 줄을 합친 덩어리 목록."""
    blocks, buf = [], ""

    def flush():
        nonlocal buf
        if buf:
            blocks.append(buf)
            buf = ""

    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            flush()
            continue
        if BULLET.match(s) or LABEL.match(s):            # 새 항목이 시작되면 앞 줄은 끝난 것
            flush()
        first = not buf
        buf = f"{buf} {s}" if buf else s
        if continues(s):
            continue
        if ends_sentence(s) or LABEL.match(s) or (first and is_heading(s)):
            flush()
    flush()
    return blocks


def is_heading(sentence):
    """서술어도 숫자도 없는 짧은 조각(소제목 등)."""
    s = sentence.strip()
    if len(s) >= HEADING_MAX or re.search(r"\d", s):
        return False
    return not any(_base(t.tag) in PRED_TAGS for t in _kiwi.tokenize(s))


def extract_claims_by_line(text):
    out = []
    for block in split_blocks(text):
        out += [c for c in extract_claims(block) if not is_heading(c)]
    return out
