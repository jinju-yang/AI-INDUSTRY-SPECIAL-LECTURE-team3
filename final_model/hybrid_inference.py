
import os
import json
import re
import time
import requests
import numpy as np

from pathlib import Path
from factcheck import Retriever, tokens
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent

LABELS = [
    "근거 있음",
    "판단 불가",
    "근거와 모순"
]

PROB_KEYS = [
    "entailment",
    "neutral",
    "contradiction"
]

NLI_ENDPOINT = os.environ.get("AZURE_NLI_ENDPOINT")
NLI_KEY = os.environ.get("AZURE_NLI_KEY")

OPENAI_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT")
OPENAI_KEY = os.environ.get("AZURE_OPENAI_KEY")
OPENAI_DEPLOYMENT = os.environ.get("AZURE_OPENAI_DEPLOYMENT")

corpus = json.loads(
    (BASE_DIR / "data/corpus_team.json")
    .read_text(encoding="utf-8")
)

llm_system_prompt = (
    BASE_DIR / "llm_system_prompt.txt"
).read_text(encoding="utf-8")


class WeightedRetriever(Retriever):

    def search_weighted(
        self,
        query,
        k=3,
        bm25_weight=0.8,
        tfidf_weight=0.2
    ):

        b = np.array(
            self.bm25.get_scores(tokens(query))
        )

        c = cosine_similarity(
            self.vec.transform([query]),
            self.M
        ).ravel()

        def norm(x):
            return (
                (x - x.min())
                / (x.max() - x.min() + 1e-9)
            )

        scores = (
            bm25_weight * norm(b)
            + tfidf_weight * norm(c)
        )

        idx = np.argsort(-scores)[:k]

        return [
            (int(i), float(scores[i]))
            for i in idx
        ]

def nli_predict(claim, premises):

    start = time.perf_counter()

    response = requests.post(
        NLI_ENDPOINT,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {NLI_KEY}"
        },
        json={
            "claim": claim,
            "premises": premises
        },
        timeout=70
    )

    response.raise_for_status()

    result = response.json()

    probs = np.array([
        [p[key] for key in PROB_KEYS]
        for p in result["probabilities"]
    ], dtype=float)

    # 응답 무결성 검사
    if probs.shape != (len(premises), 3):
        raise ValueError("Invalid probability shape")

    if not np.isfinite(probs).all():
        raise ValueError("Non-finite probability")

    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("Probability out of range")

    if not np.allclose(
        probs.sum(axis=1),
        1.0,
        atol=1e-5,
        rtol=0
    ):
        raise ValueError("Invalid probability sum")

    return {
        "probabilities": probs,
        "latency_sec": time.perf_counter() - start,
        "http_status": response.status_code
    }

def aggregate_nli(
    probs,
    th_ent=0.30,
    th_con=0.65
):

    ent = float(probs[:, 0].max())
    neu = float(probs[:, 1].max())
    con = float(probs[:, 2].max())

    ent_pass = ent >= th_ent
    con_pass = con >= th_con

    if ent_pass and con_pass:
        label = (
            "근거 있음"
            if ent >= con
            else "근거와 모순"
        )

    elif ent_pass:
        label = "근거 있음"

    elif con_pass:
        label = "근거와 모순"

    else:
        label = "판단 불가"

    return {
        "label": label,
        "ent_score": ent,
        "neu_score": neu,
        "con_score": con,
        "ent_rank": int(np.argmax(probs[:, 0])),
        "con_rank": int(np.argmax(probs[:, 2]))
    }

def extract_routing_features(claim):

    has_number = bool(
        re.search(r"\d", claim)
    )

    has_condition = bool(
        re.search(
            r"경우|이상|이하|미만|초과|최소|최대|"
            r"한해|한하여|만약",
            claim
        )
    )

    has_negation = bool(
        re.search(
            r"않|없|금지|금기|불가|아니|안 된다",
            claim
        )
    )

    return {
        "has_number": has_number,
        "has_condition": has_condition,
        "has_negation": has_negation,
        "complex_claim": (
            has_number
            or has_condition
            or has_negation
        )
    }

def should_route(nli_label, features):

    return (
        nli_label == "근거 있음"
        and features["complex_claim"]
    )

def llm_predict(claim, retrieved):

    evidence_ids = [
        eid + 1
        for eid, _ in retrieved
    ]

    evidence_text = "\n".join(
        f"[근거{eid+1}] {corpus[eid]['text']}"
        for eid, _ in retrieved
    )

    user_prompt = (
        f"[주장]\n{claim}\n\n"
        f"[근거 문장]\n{evidence_text}"
    )

    url = (
        OPENAI_ENDPOINT.rstrip("/")
        + f"/openai/deployments/{OPENAI_DEPLOYMENT}"
        + "/chat/completions"
        + "?api-version=2024-10-21"
    )

    start = time.perf_counter()

    response = requests.post(
        url,
        headers={
            "Content-Type": "application/json",
            "api-key": OPENAI_KEY
        },
        json={
            "messages": [
                {
                    "role": "system",
                    "content": llm_system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            "temperature": 0,
            "max_tokens": 150
        },
        timeout=60
    )

    response.raise_for_status()

    result = response.json()
    choice = result["choices"][0]

    if choice.get("finish_reason") != "stop":
        raise ValueError("Incomplete LLM response")

    raw = choice["message"]["content"].strip()

    parsed = json.loads(raw)

    label = parsed.get("label")
    evidence = parsed.get("evidence")
    reason = parsed.get("reason")

    if label not in LABELS:
        raise ValueError("Invalid LLM label")

    # 근거 번호 문자열 정규화
    if isinstance(evidence, str):
        match = re.fullmatch(
            r"(?:근거\s*)?(\d+)",
            evidence.strip()
        )

        if match:
            evidence = int(match.group(1))

    if evidence is not None:

        if type(evidence) is not int:
            raise ValueError("Invalid evidence format")

        if evidence not in evidence_ids:
            raise ValueError("Unknown evidence ID")

    if (
        label in ["근거 있음", "근거와 모순"]
        and evidence is None
    ):
        raise ValueError("Missing supporting evidence")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Missing LLM reason")

    return {
        "label": label,
        "evidence": evidence,
        "reason": reason,
        "model": result.get("model"),
        "latency_sec": time.perf_counter() - start,
        "usage": result.get("usage", {})
    }

def hybrid_verify(claim, mode="safe"):

    if mode not in ("safe", "research"):
        raise ValueError("Invalid operating mode")

    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Empty claim")

    start = time.perf_counter()

    # NLI 검색
    nli_retrieved = retriever.search_weighted(
        claim,
        k=3,
        bm25_weight=0.8,
        tfidf_weight=0.2
    )

    premises = [
        corpus[eid]["text"]
        for eid, _ in nli_retrieved
    ]

    nli_result = nli_predict(claim, premises)

    nli = aggregate_nli(
        nli_result["probabilities"]
    )

    features = extract_routing_features(claim)

    routed = should_route(
        nli["label"], features
    )

    final = nli["label"]
    llm = None
    llm_retrieved = []
    error = None
    status = "completed"
    decision_source = "NLI"

    # 선택적 LLM 재검증
    if routed:

        llm_retrieved = retriever.search_weighted(
            claim,
            k=3,
            bm25_weight=0.5,
            tfidf_weight=0.5
        )

        try:

            llm = llm_predict(
                claim,
                llm_retrieved
            )

            if llm["label"] in [
                "판단 불가",
                "근거와 모순"
            ]:
                final = llm["label"]
                decision_source = "LLM"

        except Exception as exc:

            error = type(exc).__name__

            if mode == "safe":
                final = None
                status = "deferred"
                decision_source = "Safety Guardrail"

            else:
                status = "fallback"
                decision_source = "NLI Fallback"

    # 최종 판정 근거 구성
    evidence = None

    if decision_source == "LLM":

        if llm["evidence"] is not None:
            eid = llm["evidence"] - 1

            evidence = {
                "id": eid + 1,
                "text": corpus[eid]["text"],
                "source": corpus[eid]["source"],
                "role": "llm_selected"
            }

    elif final in ["근거 있음", "근거와 모순"]:

        rank = (
            nli["ent_rank"]
            if final == "근거 있음"
            else nli["con_rank"]
        )

        eid = nli_retrieved[rank][0]

        evidence = {
            "id": eid + 1,
            "text": corpus[eid]["text"],
            "source": corpus[eid]["source"],
            "role": "nli_selected"
        }

    # 근거 누락 방지
    if (
        mode == "safe"
        and final in ["근거 있음", "근거와 모순"]
        and evidence is None
    ):
        final = None
        status = "deferred"
        error = "MissingEvidence"
        decision_source = "Safety Guardrail"

    return {
        "claim": claim,
        "final_label": final,
        "status": status,
        "nli_label": nli["label"],
        "llm_label": (
            llm["label"] if llm else None
        ),
        "llm_called": routed,
        "decision_source": decision_source,
        "reason": (
            llm["reason"]
            if llm and decision_source == "LLM"
            else None
        ),
        "evidence": evidence,
        "nli_scores": {
            "entailment": nli["ent_score"],
            "neutral": nli["neu_score"],
            "contradiction": nli["con_score"]
        },
        "routing_features": features,
        "nli_retrieved_ids": [
            i+1 for i, _ in nli_retrieved
        ],
        "llm_retrieved_ids": [
            i+1 for i, _ in llm_retrieved
        ],
        "error": error,
        "mode": mode,
        "latency_sec": time.perf_counter() - start
    }

retriever = WeightedRetriever(corpus)
