"""URL -> 본문 텍스트. SSRF 방지(사설/로컬 IP 거부, 리다이렉트마다 재검증), timeout 10초, 응답 2MB 제한.

네이버 블로그는 모바일 주소(m.blog.naver.com/PostView.naver?blogId=..&logNo=..)로 바꿔 가져오고
div.se-main-container(신형) -> #postViewArea(구형) 순서로 본문을 뽑는다. 그 외 사이트는 trafilatura(있으면) -> bs4 휴리스틱.
"""
import ipaddress, re, socket
from urllib.parse import urlparse, urlunparse, parse_qs, urljoin

TIMEOUT = 10
MAX_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
UA = "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Mobile Safari/537.36"
ERR_BODY = "본문을 가져오지 못했어요. 글을 직접 붙여넣어 주세요"


class FetchError(Exception):
    """사용자에게 그대로 보여줄 수 있는 메시지를 담는다."""


def _is_public_ip(ip):
    a = ipaddress.ip_address(ip)
    if getattr(a, "ipv4_mapped", None):
        a = a.ipv4_mapped
    return a.is_global and not (a.is_multicast or a.is_loopback or a.is_link_local or a.is_private or a.is_reserved or a.is_unspecified)


def check_url(url):
    """http/https 만, 포트 80/443 만, 호스트가 가리키는 모든 IP 가 공인 주소일 때만 통과. 실패하면 FetchError."""
    try:
        p = urlparse(url.strip())
    except Exception:
        raise FetchError("올바른 주소가 아니에요.")
    if p.scheme not in ("http", "https") or not p.hostname:
        raise FetchError("http 또는 https 주소만 사용할 수 있어요.")
    if p.username or p.password:
        raise FetchError("주소에 계정 정보를 넣을 수 없어요.")
    try:
        port = p.port or (443 if p.scheme == "https" else 80)
    except ValueError:
        raise FetchError("올바른 주소가 아니에요.")
    if port not in (80, 443):
        raise FetchError("80/443 포트의 주소만 사용할 수 있어요.")
    host = p.hostname
    if host.lower() in ("localhost",) or host.lower().endswith((".localhost", ".local", ".internal")):
        raise FetchError("내부 주소는 사용할 수 없어요.")
    try:        # 10진수/16진수 등 변형 표기도 getaddrinfo 가 풀어 주므로 해석된 IP 로 검사한다
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise FetchError("주소를 찾을 수 없어요.")
    ips = {i[4][0].split("%")[0] for i in infos}
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        raise FetchError("내부 주소는 사용할 수 없어요.")
    return url.strip()


def naver_mobile_url(url):
    """blog.naver.com / m.blog.naver.com 글 주소 -> https://m.blog.naver.com/PostView.naver?blogId=..&logNo=.. . 해당 없으면 None."""
    p = urlparse(url.strip())
    if (p.hostname or "").lower() not in ("blog.naver.com", "m.blog.naver.com"):
        return None
    q = parse_qs(p.query)
    blog_id = (q.get("blogId") or [None])[0]
    log_no = (q.get("logNo") or [None])[0]
    if not (blog_id and log_no):
        m = re.match(r"^/([A-Za-z0-9_\-.]+)/(\d+)/?$", p.path)       # blog.naver.com/<id>/<logNo>
        if m:
            blog_id, log_no = m.group(1), m.group(2)
    if not (blog_id and log_no and log_no.isdigit()):
        return None
    return f"https://m.blog.naver.com/PostView.naver?blogId={blog_id}&logNo={log_no}"


def _get(url, session=None):
    """리다이렉트를 직접 따라가며 매 단계 check_url. 본문은 MAX_BYTES 까지만 읽는다. 반환: (html 문자열, 최종 url)"""
    import requests
    s = session or requests.Session()
    cur = url
    for _ in range(MAX_REDIRECTS + 1):
        check_url(cur)
        try:
            r = s.get(cur, headers={"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9"}, timeout=TIMEOUT,
                      stream=True, allow_redirects=False)
        except requests.exceptions.RequestException:
            raise FetchError(ERR_BODY)
        try:
            if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
                nxt = r.headers.get("Location")
                if not nxt:
                    raise FetchError(ERR_BODY)
                cur = urljoin(cur, nxt)
                continue
            if r.status_code != 200:
                raise FetchError(ERR_BODY)
            buf = bytearray()
            for chunk in r.iter_content(65536):
                buf += chunk
                if len(buf) > MAX_BYTES:
                    raise FetchError("페이지가 너무 커서 가져올 수 없어요. 글을 직접 붙여넣어 주세요")
            enc = r.encoding if r.encoding and r.encoding.lower() != "iso-8859-1" else (r.apparent_encoding or "utf-8")
            return bytes(buf).decode(enc, errors="replace"), cur
        finally:
            r.close()
    raise FetchError("리다이렉트가 너무 많아요.")


def _clean(text):
    text = text.replace("​", "").replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def extract_naver(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    node = soup.select_one("div.se-main-container") or soup.select_one("#postViewArea")
    if node is None:
        return "", ""
    for t in node.select("script, style"):
        t.decompose()
    title = ""
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        title = og["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    # 문단(se-text-paragraph / <p>) 단위 줄바꿈 유지
    paras = [p.get_text(" ", strip=True) for p in node.select("p.se-text-paragraph, p")]
    text = "\n".join(x for x in paras if x) if paras else node.get_text("\n", strip=True)
    return _clean(text), title


def extract_generic(html):
    title = ""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        og = soup.find("meta", property="og:title")
        title = (og.get("content") if og and og.get("content") else (soup.title.string if soup.title and soup.title.string else "")).strip()
    except Exception:
        soup = None
    text = ""
    try:
        import trafilatura
        text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
    except Exception:
        text = ""
    if len(text.strip()) < 30 and soup is not None:       # 휴리스틱: <article>/<main> 또는 가장 긴 <div> 의 <p>
        for t in soup.select("script, style, nav, header, footer, aside, form"):
            t.decompose()
        node = soup.find("article") or soup.find("main") or soup.body
        if node is not None:
            ps = [p.get_text(" ", strip=True) for p in node.find_all("p")]
            text = "\n".join(x for x in ps if len(x) > 15) or node.get_text("\n", strip=True)
    return _clean(text), title


def fetch_article(url, getter=None):
    """url -> (title, text). 실패하면 FetchError. getter(url) -> (html, final_url) 는 테스트에서 가짜로 바꿀 수 있다."""
    getter = getter or _get
    check_url(url)
    mobile = naver_mobile_url(url)
    if mobile:
        html, _ = getter(mobile)
        text, title = extract_naver(html)
        title = re.sub(r"\s*:\s*네이버 블로그\s*$", "", title)
    else:
        html, _ = getter(url)
        text, title = extract_generic(html)
    if len(text) < 20:
        raise FetchError(ERR_BODY)
    return title, text
