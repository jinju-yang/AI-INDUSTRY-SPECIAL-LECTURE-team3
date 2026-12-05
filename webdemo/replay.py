"""시연 영상용 재생: webdemo.record 로 '실제 모델을 돌려 저장한' 결과를 같은 입력에 그대로 돌려준다.
판정을 손으로 적는 곳은 없다. DEMO_REPLAY=저장파일 로 켠다."""
import hashlib, json, os
from webdemo.claims import normalize_text


def key(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def load(path):
    if not path or not os.path.isfile(path):
        return {}
    return json.load(open(path, encoding="utf-8"))


def save(path, text, response, meta):
    data = load(path)
    data[key(text)] = {"meta": meta, "response": response}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def lookup(data, text):
    hit = data.get(key(text))
    return None if hit is None else {**hit["response"], "replayed": True, "recorded_at": hit["meta"].get("recorded_at")}
