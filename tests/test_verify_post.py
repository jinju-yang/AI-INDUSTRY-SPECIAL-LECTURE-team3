"""verify_post / train_final 테스트. GPU·Azure 키·학습된 모델 없이 CPU에서 돈다.

  python tests/test_verify_post.py          # 또는 python -m pytest tests -q
- 판정 규칙(임계값·결합 규칙) 단위 테스트
- 가짜 scorer 를 주입해 샘플 글 2개로 verify 출력 스키마·프리셋·LLM 키 없음 처리 검증
- 아주 작은 랜덤 BERT 로 train_final.py -> 저장 -> 로드 -> verify 까지 끝에서 끝까지 실행(정확도는 의미 없음, 동작 확인용)
"""
import json, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from verify_pipeline import FinalVerifier, decide_thresholds, load_config, ENT, NEU, CON
from hybrid_eval import rule_a, rule_b, rule_c, rule_d

POST1 = json.load(open("data/sample_post_glp1.json", encoding="utf-8"))["text"]
POST2 = "마운자로는 전문의약품이라 의사 처방이 있어야 해요. 임신 중에는 맞으면 안 된다. 어제 병원에 갔어요."


class FakeScorer:
    """문장 길이로 결정적인 확률을 내는 가짜 모델: 근거마다 [ent, neu, con] 이 달라진다."""
    def proba_batch(self, premises, claim):
        out = []
        for j, p in enumerate(premises):
            r = (len(p) + 3 * len(claim) + 7 * j) % 10 / 10
            v = np.array([r, 1 - r, 0.05 + 0.1 * j])
            out.append(v / v.sum())
        return np.array(out)


def test_threshold_rule_matches_original_decide():
    from factcheck import decide
    rng = np.random.default_rng(0)
    ko = {"entailment": ENT, "neutral": NEU, "contradiction": CON}
    for _ in range(500):
        P = rng.dirichlet([1, 1, 1], size=3)
        for th in (0.3, 0.5, 0.7):
            want = ko[decide(list(P), th)[0]]
            assert decide_thresholds(P[:, 0].max(), P[:, 2].max(), th, th) == want


def test_threshold_rule_matches_threshold_eval_grid():
    from threshold_eval import decide2, GRID
    rng = np.random.default_rng(1)
    ent, con = np.round(rng.random(200), 2), np.round(rng.random(200), 2)
    for te in GRID[::3]:
        for tc in GRID[::3]:
            got = decide2(ent, con, te, tc)
            assert all(g == decide_thresholds(e, c, te, tc) for g, e, c in zip(got, ent, con))


def test_combine_rules():
    assert rule_a(ENT, NEU) == NEU and rule_a(ENT, CON) == ENT and rule_a(CON, NEU) == CON
    assert rule_b(ENT, CON) == CON and rule_b(NEU, CON) == CON and rule_b(CON, ENT) == CON and rule_b(ENT, NEU) == ENT
    assert rule_c(ENT, ENT) == ENT and rule_c(ENT, NEU) == NEU and rule_c(CON, NEU) == NEU
    assert rule_d(ENT, NEU) == NEU and rule_d(ENT, CON) == CON


def _verifier(**kw):
    return FinalVerifier(load_config(), scorer=FakeScorer(), **kw)


def test_verify_schema_on_two_sample_posts():
    v = _verifier()
    for post in (POST1, POST2):
        res = v.verify(post)
        assert len(res) >= 1
        for r in res:
            assert r["label"] in (ENT, NEU, CON)
            assert len(r["evidence"]) == 3 and set(r["probs"]) == {ENT, NEU, CON}
            assert 0 <= r["confidence"] <= 1 and isinstance(r["reason"], str) and r["reason"]
            for e in r["evidence"]:
                assert {"id", "text", "source", "score", "p_ent", "p_neu", "p_con"} <= set(e)
                assert abs(e["p_ent"] + e["p_neu"] + e["p_con"] - 1) < 1e-4
    assert all("어제 병원에 갔어요" not in r["claim"] for r in v.verify(POST2))   # 경험담은 주장에서 제외


def test_presets_and_overrides_change_labels():
    v = _verifier()
    loose = v.verify(POST1, preset="default")
    strict = v.verify(POST1, th_ent=0.999, th_con=0.999)
    assert sum(r["label"] == ENT for r in strict) <= sum(r["label"] == ENT for r in loose)
    assert all(r["label"] == NEU for r in strict)


def test_combine_with_llm_stub_and_without_key():
    called = []
    def llm(claim, texts):
        called.append(claim)
        return NEU, None
    v = _verifier(llm_fn=llm)
    base = v.verify(POST1, th_ent=0.5, th_con=0.5, combine="none")
    comb = v.verify(POST1, th_ent=0.5, th_con=0.5, combine="a")
    assert called and all(c["label"] != ENT for c in comb)            # LLM 이 전부 판단 불가 -> 근거 있음은 모두 내려감
    for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_KEY", "AZURE_OPENAI_DEPLOYMENT"):
        os.environ.pop(k, None)
    v2 = _verifier()                                                   # 기본 llm_fn: 키 없음 -> 건너뜀
    for r in v2.verify(POST1, combine="a"):
        assert r["llm_label"] is None and "생략" in r["llm_status"] and r["label"] == r["bert_label"]


def test_end_to_end_with_tiny_model():
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    corpus = json.load(open("data/corpus_team.json", encoding="utf-8"))
    claims = json.load(open("data/team_claims_v7.json", encoding="utf-8"))
    chars = sorted({ch for t in [c["text"] for c in corpus] + [c["claim"] for c in claims] + [POST1, POST2] for ch in t if not ch.isspace()})
    with tempfile.TemporaryDirectory() as td:
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
        open(os.path.join(td, "vocab.txt"), "w", encoding="utf-8").write("\n".join(vocab))
        tok = BertTokenizerFast(os.path.join(td, "vocab.txt"), do_lower_case=False)
        init = os.path.join(td, "tiny_init")
        tok.save_pretrained(init)
        BertForSequenceClassification(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                                 intermediate_size=64, max_position_embeddings=128, num_labels=3)).save_pretrained(init)
        out = os.path.join(td, "final")
        env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONUTF8="1")
        r = subprocess.run([sys.executable, "train_final.py", "--init", init, "--out", out, "--epochs", "1", "--max-len", "64"],
                           capture_output=True, text=True, encoding="utf-8", env=env)
        assert r.returncode == 0, r.stdout[-500:] + r.stderr[-800:]
        meta = json.load(open(os.path.join(out, "train_meta.json"), encoding="utf-8"))
        assert meta["n_claims"] == 333 and meta["max_len"] == 64 and "labels_sha256" in meta
        cfg = dict(load_config(), model_dir=out)
        res = FinalVerifier(cfg).verify(POST2)
        assert res and all(r["label"] in (ENT, NEU, CON) for r in res)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                fails += 1
                print("FAIL", name, type(e).__name__, str(e)[:600])
    sys.exit(1 if fails else 0)
