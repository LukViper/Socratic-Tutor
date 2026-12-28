"""Lazy loaders for local NLP models."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from socratic_tutor.config import EMBEDDING_MODEL, LOW_MEMORY, NLI_MODEL, SPACY_MODEL


@lru_cache(maxsize=1)
def get_embedder() -> Any:
    if LOW_MEMORY:
        return None
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_spacy() -> Any:
    import spacy

    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        from spacy.cli import download

        download(SPACY_MODEL)
        return spacy.load(SPACY_MODEL)


@lru_cache(maxsize=1)
def get_nli() -> tuple[Any, Any] | None:
    if LOW_MEMORY:
        return None
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
        model.eval()
        return tokenizer, model
    except Exception:
        return None


def embed_texts(texts: list[str]):
    import numpy as np

    if not texts:
        return np.zeros((0, 384), dtype="float32")
    embedder = get_embedder()
    if embedder is None:
        return np.zeros((len(texts), 384), dtype="float32")
    vectors = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return vectors


def cosine_sim(a, b) -> float:
    import numpy as np

    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))


def max_similarity(query: str, candidates: list[str]) -> tuple[float, str | None]:
    if not query or not candidates:
        return 0.0, None
    if LOW_MEMORY:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        matrix = TfidfVectorizer(ngram_range=(1, 2)).fit_transform([query, *candidates])
        scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        best = int(scores.argmax())
        return float(scores[best]), candidates[best]
    vectors = embed_texts([query, *candidates])
    query_vec = vectors[0]
    best_score = -1.0
    best_text = None
    for idx, text in enumerate(candidates, start=1):
        score = cosine_sim(query_vec, vectors[idx])
        if score > best_score:
            best_score = score
            best_text = text
    return float(best_score), best_text


def nli_label(premise: str, hypothesis: str) -> dict[str, Any]:
    loaded = get_nli()
    if loaded is None:
        return {"label": "unknown", "scores": {}}
    tokenizer, model = loaded
    import torch

    encoded = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    with torch.no_grad():
        logits = model(**encoded).logits[0]
        probs = torch.softmax(logits, dim=-1)
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    scores = {id2label[i]: float(probs[i]) for i in range(len(probs))}
    label = max(scores, key=scores.get)
    if "entail" in label:
        mapped = "entailment"
    elif "contradict" in label:
        mapped = "contradiction"
    elif "neutral" in label:
        mapped = "neutral"
    else:
        mapped = label
    return {"label": mapped, "scores": scores}
