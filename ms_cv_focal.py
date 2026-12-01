"""도메인 학습 효과 측정: 글(URL) 단위 5-fold 교차검증.
1단계 모델(out/klue_model)에서 시작해, 학습 fold의 라벨로 추가 학습 -> 평가 fold 주장에 전체 파이프라인(검색 top3 + 판정)을 적용.
같은 글의 주장이 학습/평가에 섞이지 않는다. 결과: cv_pred.json + 요약 출력."""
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



ALPHA = float(os.environ.get("ALPHA", "0.5"))
GAMMA = float(os.environ.get("GAMMA", "2.0"))


class WeightedTrainer(Trainer):

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self, model, inputs,
        return_outputs=False,
        num_items_in_batch=None
    ):
        labels = inputs["labels"]

        model_inputs = {
            k: v for k, v in inputs.items()
            if k != "labels"
        }

        outputs = model(**model_inputs)
        logits = outputs.logits.float()

        weights = self.class_weights.to(logits.device)

        import torch.nn.functional as F

        log_probs = F.log_softmax(logits, dim=-1)

        log_pt = log_probs.gather(
            1, labels.unsqueeze(1)
        ).squeeze(1)

        pt = log_pt.exp()
        w = weights[labels]

        loss = (
            -w * (1 - pt).pow(GAMMA) * log_pt
        ).sum() / w.sum().clamp_min(1e-8)

        return (loss, outputs) if return_outputs else loss



from transformers import set_seed

SEED = int(os.environ.get("SEED", "42"))
set_seed(SEED)

groups = [c["url"] for c in claims]
out = [None] * len(claims)
for f, (tr, te) in enumerate(GroupKFold(5).split(claims, groups=groups)):
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained("out/klue_model", num_labels=3)
    P = pairs_for([claims[i] for i in tr])
    bs = 16
    args = TrainingArguments(seed=SEED, data_seed=SEED, output_dir="out/cv_ckpt", num_train_epochs=EPOCHS, learning_rate=LR, per_device_train_batch_size=bs,
                             save_strategy="no", fp16=torch.cuda.is_available(), warmup_steps=int(0.1 * len(P) / bs * EPOCHS),
                             weight_decay=0.01, logging_steps=1000, report_to="none")

    counts = np.bincount(
        [y for _, _, y in P],
        minlength=3
    ).astype(float)

    weights = (
        counts.sum() / (3 * np.maximum(counts, 1))
    ) ** ALPHA

    weights = weights / weights.mean()

    print(
        f"Fold {f} | alpha={ALPHA} "
        f"| counts={counts.astype(int)} "
        f"| weights={weights.round(3)}",
        flush=True
    )

    WeightedTrainer(
        model=model,
        args=args,
        train_dataset=DS(P),
        class_weights=torch.tensor(
            weights, dtype=torch.float32
        )
    ).train()

    model.to(dev).eval()
    for i in te:
        c = claims[i]
        hits = R.search(c["claim"], 3)
        probs = [proba(model, corpus[j]["text"], c["claim"]) for j, _ in hits]
        l5, _ = decide(probs, 0.5)
        out[i] = dict(id=c["id"], claim=c["claim"], final=c["final"], agree=c["agree"], fold=f, pred=KO[l5],
                      ent=round(float(max(p[0] for p in probs)), 2), con=round(float(max(p[2] for p in probs)), 2),
                      top=[j for j, _ in hits], ev=c["ev"])
    print(f"fold {f} done: train pairs {len(P)}, test claims {len(te)}", flush=True)
    del model; torch.cuda.empty_cache(); shutil.rmtree("out/cv_ckpt", ignore_errors=True)

json.dump(out, open(f"ms_focal_a{ALPHA:.2f}_g{GAMMA:.1f}_s{SEED}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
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
