"""도메인 학습 공통 모듈 (train_final.py, run_all.py 에서 공유).

- 라벨 파일 읽기(JSON/CSV), (premise, claim, label) 쌍 만들기, 학습, 확률 계산
- 쌍 만드는 규칙과 학습 설정은 기존 cv_domain.py / ms_cv_domain.py 와 같다.
  근거 있음/모순 주장: 정답 근거(ev)마다 한 쌍. 판단 불가 주장: 검색 top-3 를 premise 로 쓴 '판단 불가' 쌍.
  (cv_domain.py 는 ev 가 비어 있는 근거있음/모순 주장도 판단 불가 쌍으로 만들었다. 현재 v7 라벨에는 그런 주장이 0건이라 결과는 같고,
   라벨 재검토 후 생길 수 있어 여기서는 잘못된 라벨의 쌍을 만들지 않도록 건너뛰고 경고한다.)
- torch/transformers 는 학습·추론 함수 안에서만 import 한다(라벨 파싱만 쓰는 스크립트가 무겁지 않게).
"""
import csv, json, os, warnings

LABELS = ["entailment", "neutral", "contradiction"]
KO = ["근거 있음", "판단 불가", "근거와 모순"]          # 모델 출력 인덱스 순서와 같다
KO2I = {k: i for i, k in enumerate(KO)}
DEFAULT = dict(epochs=5, lr=2e-5, bs=16, max_len=192, warmup=0.1, wd=0.01)


def load_labels(path):
    """라벨 파일 -> [{id, claim, final, ev(list[int]), url, agree?}, ...].
    JSON(team_claims_v7.json 형식) 또는 CSV(열: id, claim, final, ev(';'로 구분), url, agree(선택))."""
    if path.lower().endswith(".csv"):
        rows = []
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            ev = [int(x) for x in str(r.get("ev", "")).replace(",", ";").split(";") if x.strip() != ""]
            rows.append(dict(id=r["id"], claim=r["claim"], final=r["final"].strip(), ev=ev, url=r.get("url", r["id"]),
                             agree=str(r.get("agree", "")).lower() in ("true", "1", "예", "y")))
        claims = rows
    else:
        claims = json.load(open(path, encoding="utf-8"))
    for c in claims:
        if c["final"] not in KO2I:
            raise ValueError(f"{c.get('id')}: 알 수 없는 라벨 {c['final']!r} (허용: {KO})")
        c["ev"] = list(c.get("ev") or [])
    return claims


def build_pairs(claims, corpus, retriever):
    """(premise, claim, label_idx) 목록. 반환: (pairs, 건너뛴 claim id 목록)"""
    pairs, skipped = [], []
    for c in claims:
        y = KO2I[c["final"]]
        if y != 1:
            if not c["ev"]:
                skipped.append(c["id"])
                continue
            pairs += [(corpus[i]["text"], c["claim"], y) for i in c["ev"]]
        else:
            pairs += [(corpus[i]["text"], c["claim"], 1) for i, _ in retriever.search(c["claim"], 3)]
    if skipped:
        warnings.warn(f"근거(ev)가 없는 근거있음/모순 주장 {len(skipped)}건은 학습에서 제외: {skipped[:10]}{'...' if len(skipped) > 10 else ''}")
    return pairs, skipped


def train_model(pairs, init, seed=42, out_dir=None, ckpt_dir="out/_ckpt", epochs=DEFAULT["epochs"], lr=DEFAULT["lr"],
                bs=DEFAULT["bs"], max_len=DEFAULT["max_len"], warmup=DEFAULT["warmup"], wd=DEFAULT["wd"]):
    """init(1단계 모델 폴더)에서 pairs 로 추가 학습. 학습된 (model, tokenizer) 반환, out_dir 이 있으면 저장."""
    import shutil, torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, set_seed
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(init)
    model = AutoModelForSequenceClassification.from_pretrained(init, num_labels=3)
    enc = tok([p for p, _, _ in pairs], [h for _, h, _ in pairs], truncation=True, max_length=max_len,
              padding="max_length", return_token_type_ids=False)
    y = [l for _, _, l in pairs]

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(y)
        def __getitem__(self, i):
            d = {k: torch.tensor(v[i]) for k, v in enc.items()}
            d["labels"] = torch.tensor(y[i])
            return d

    extra = {}
    try:   # data_seed 는 accelerate>=1.1 필요(Colab 최신 버전은 가능). 구버전 로컬에서는 seed 만 쓴다
        from importlib.metadata import version
        if tuple(int(x) for x in version("accelerate").split(".")[:2]) >= (1, 1):
            extra["data_seed"] = seed
    except Exception:
        pass
    args = TrainingArguments(seed=seed, **extra, output_dir=ckpt_dir, num_train_epochs=epochs, learning_rate=lr,
                             per_device_train_batch_size=bs, save_strategy="no", fp16=torch.cuda.is_available(),
                             warmup_steps=int(warmup * len(pairs) / bs * epochs), weight_decay=wd, logging_steps=1000,
                             report_to="none")
    Trainer(model=model, args=args, train_dataset=DS()).train()
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
    return model, tok


class Scorer:
    """학습된 model/tokenizer 로 (premise, claim) 확률 [ent, neu, con] 을 계산."""

    def __init__(self, model, tok, max_len=DEFAULT["max_len"], device=None):
        import torch
        self.torch, self.tok, self.max_len = torch, tok, max_len
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.dev).eval()

    @classmethod
    def from_dir(cls, path, max_len=DEFAULT["max_len"]):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        return cls(AutoModelForSequenceClassification.from_pretrained(path), AutoTokenizer.from_pretrained(path), max_len)

    def proba(self, premise, claim):
        return self.proba_batch([premise], claim)[0]

    def proba_batch(self, premises, claim):
        enc = self.tok(list(premises), [claim] * len(premises), truncation=True, max_length=self.max_len, padding=True,
                       return_tensors="pt", return_token_type_ids=False).to(self.dev)
        with self.torch.no_grad():
            return self.torch.softmax(self.model(**enc).logits, -1).cpu().numpy()
