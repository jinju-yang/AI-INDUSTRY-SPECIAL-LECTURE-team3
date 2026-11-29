"""도메인 학습 효과 측정: 글(URL) 단위 5-fold 교차검증.
1단계 모델(out/klue_model)에서 시작해, 학습 fold의 라벨로 추가 학습 -> 평가 fold 주장에 전체 파이프라인(검색 top3 + 판정)을 적용.
같은 글의 주장이 학습/평가에 섞이지 않는다. 결과: cv_pred_syn.json + 요약 출력."""
import json, os, sys, shutil
import numpy as np, torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from factcheck import Retriever, decide, KO

LABELS = ["entailment", "neutral", "contradiction"]
KO2I = {"근거 있음": 0, "판단 불가": 1, "근거와 모순": 2}
ML = 192
EPOCHS = int(os.environ.get("EPOCHS", 5)); LR = float(os.environ.get("LR", 2e-5))
corpus = json.load(open("data/corpus_team.json", encoding="utf-8"))
claims = json.load(open("data/team_claims_v7.json", encoding="utf-8"))
R = Retriever(corpus)
tok = AutoTokenizer.from_pretrained("out/klue_model")
dev = "cuda" if torch.cuda.is_available() else "cpu"

def pairs_for(cs):
    P = []
    for c in cs:
        y = KO2I[c["final"]]
        if y != 1 and c["ev"]:
            P += [(corpus[i]["text"], c["claim"], y) for i in c["ev"]]
        else:
            P += [(corpus[i]["text"], c["claim"], 1) for i, _ in R.search(c["claim"], 3)]
    return P


import re, random
ANT = [("불가능","가능"),("가능","불가능"),("없습니다","있습니다"),("있습니다","없습니다"),("없어요","있어요"),("있어요","없어요"),
       ("불필요","필요"),("필요","불필요"),("증가","감소"),("감소","증가"),("전문의약품","일반의약품"),("허용","금지"),("금지","허용"),
       ("이상","미만"),("미만","이상"),("높","낮"),("낮","높"),("주 1회","매일"),("반드시","필요 없이"),("후에만","없이도")]
def perturb(claim, rng):
    outs = []
    nums = list(re.finditer(r"\d+(?:\.\d+)?", claim))
    if nums:
        m = rng.choice(nums); v = float(m.group())
        nv = v * rng.choice([2, 3, 0.5, 4]) if v else 5
        nv = str(int(nv)) if float(nv).is_integer() else str(round(nv, 1))
        if nv != m.group(): outs.append(claim[:m.start()] + nv + claim[m.end():])
    cand = [(a, b) for a, b in ANT if a in claim]
    if cand:
        a, b = rng.choice(cand); outs.append(claim.replace(a, b, 1))
    return outs
def synth(cs, seed=0):
    rng = random.Random(seed); P = []
    for c in cs:
        if c["final"] == "근거 있음" and c["ev"]:
            for t in perturb(c["claim"], rng)[:2]:
                if t != c["claim"]: P += [(corpus[i]["text"], t, 2) for i in c["ev"][:1]]
    return P
SYN = int(os.environ.get("SYN", 1))

class DS(torch.utils.data.Dataset):
    def __init__(self, P):
        e = tok([p for p, _, _ in P], [h for _, h, _ in P], truncation=True, max_length=ML, padding="max_length", return_token_type_ids=False)
        self.e, self.y = e, [y for _, _, y in P]
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        d = {k: torch.tensor(v[i]) for k, v in self.e.items()}; d["labels"] = torch.tensor(self.y[i]); return d

def proba(model, premise, claim):
    enc = tok(premise, claim, truncation=True, max_length=ML, return_tensors="pt", return_token_type_ids=False).to(dev)
    with torch.no_grad():
        return torch.softmax(model(**enc).logits[0], -1).cpu().numpy()

_u = {}
groups = [_u.setdefault(c["url"], len(_u)) for c in claims]
out = [None] * len(claims)
for f, (tr, te) in enumerate(GroupKFold(5).split(claims, groups=groups)):
    model = AutoModelForSequenceClassification.from_pretrained("out/klue_model", num_labels=3)
    P = pairs_for([claims[i] for i in tr]); S = synth([claims[i] for i in tr]) if SYN else []; P += S; NS = len(S)
    bs = 16
    args = TrainingArguments(output_dir="out/cv_ckpt", num_train_epochs=EPOCHS, learning_rate=LR, per_device_train_batch_size=bs,
                             save_strategy="no", fp16=torch.cuda.is_available(), warmup_steps=int(0.1 * len(P) / bs * EPOCHS),
                             weight_decay=0.01, logging_steps=1000, report_to="none")
    Trainer(model=model, args=args, train_dataset=DS(P)).train()
    model.to(dev).eval()
    for i in te:
        c = claims[i]
        hits = R.search(c["claim"], 3)
        probs = [proba(model, corpus[j]["text"], c["claim"]) for j, _ in hits]
        l5, _ = decide(probs, 0.5)
        out[i] = dict(id=c["id"], claim=c["claim"], final=c["final"], agree=c["agree"], fold=f, pred=KO[l5],
                      ent=round(float(max(p[0] for p in probs)), 2), con=round(float(max(p[2] for p in probs)), 2),
                      top=[j for j, _ in hits], ev=c["ev"])
    print(f"fold {f} done: train pairs {len(P)} (synthetic contradictions {NS}), test claims {len(te)}", flush=True)
    del model; torch.cuda.empty_cache(); shutil.rmtree("out/cv_ckpt", ignore_errors=True)

json.dump(out, open("cv_pred_syn.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
L = ["근거 있음", "판단 불가", "근거와 모순"]
def rep(name, rows):
    y = [o["final"] for o in rows]; p = [o["pred"] for o in rows]
    fs = sum(1 for a, b in zip(y, p) if b == "근거 있음" and a != "근거 있음")
    mc = sum(1 for a, b in zip(y, p) if a == "근거와 모순" and b != "근거와 모순")
    print(f"== {name} n={len(rows)} acc {accuracy_score(y,p):.3f} macroF1 {f1_score(y,p,average='macro'):.3f}")
    print(confusion_matrix(y, p, labels=L))
    print("잘못된 근거 있음", fs, "/ 예측 근거 있음", p.count("근거 있음"), "| 놓친 모순", mc, "/", y.count("근거와 모순"))
rep("도메인 학습 후 전체(OOF)", out)
rep("도메인 학습 후 일치 243", [o for o in out if o["agree"]])
print(classification_report([o["final"] for o in out], [o["pred"] for o in out], labels=L, zero_division=0))
