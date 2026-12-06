"""테스트용 아주 작은 랜덤 BERT + 글자 단위 토크나이저를 만든다(다운로드·GPU 불필요, 정확도 의미 없음)."""
import json, os


def make_tiny_init(td, extra_texts=()):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    corpus = json.load(open("data/corpus_team.json", encoding="utf-8"))
    claims = json.load(open("data/team_claims_v7.json", encoding="utf-8"))
    texts = [c["text"] for c in corpus] + [c["claim"] for c in claims] + list(extra_texts)
    chars = sorted({ch for t in texts for ch in t if not ch.isspace()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    open(os.path.join(td, "vocab.txt"), "w", encoding="utf-8").write("\n".join(vocab))
    tok = BertTokenizerFast(os.path.join(td, "vocab.txt"), do_lower_case=False)
    init = os.path.join(td, "tiny_init")
    tok.save_pretrained(init)
    BertForSequenceClassification(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                             intermediate_size=64, max_position_embeddings=128, num_labels=3)).save_pretrained(init)
    return init
