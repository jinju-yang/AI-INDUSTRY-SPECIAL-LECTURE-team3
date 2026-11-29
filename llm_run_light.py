"""설치 없이(파이썬 기본 기능만) Azure OpenAI로 판정. 검색은 이미 끝난 data/llm_inputs_v7.json을 사용.
사용: set AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_KEY / AZURE_OPENAI_DEPLOYMENT 후
      python llm_run_light.py --limit 20 --out data/llm_pred_test.json
      python llm_run_light.py --out data/llm_pred_v7.json"""
import os, re, json, sys, time, argparse, urllib.request, urllib.error
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="data/llm_pred_v7.json")
a = ap.parse_args()
ep = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/"); key = os.environ["AZURE_OPENAI_KEY"]; dep = os.environ["AZURE_OPENAI_DEPLOYMENT"]
ver = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
url = f"{ep}/openai/deployments/{dep}/chat/completions?api-version={ver}"
D = json.load(open("data/llm_inputs_v7.json", encoding="utf-8"))
items = D["items"][:a.limit or None]
preds = []; tin = tout = 0
for it in items:
    body = json.dumps({"temperature": 0, "max_tokens": 150, "messages": [{"role": "system", "content": D["system"]}, {"role": "user", "content": it["user"]}]}).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "api-key": key})
            r = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8")); break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 3: time.sleep(5 * (attempt + 1)); continue
            print("HTTP", e.code, e.read().decode("utf-8")[:300]); sys.exit(1)
    txt = r["choices"][0]["message"]["content"]; tin += r["usage"]["prompt_tokens"]; tout += r["usage"]["completion_tokens"]
    try: j = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
    except Exception: j = {"label": "판단 불가", "evidence": None, "reason": "파싱 실패: " + txt[:80]}
    j["id"] = it["id"]; preds.append(j); print(it["id"], j["label"], flush=True)
json.dump(preds, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"사용 토큰: 입력 {tin} / 출력 {tout} ({len(preds)}건)")
