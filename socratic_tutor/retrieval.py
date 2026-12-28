"""Hybrid BM25 + dense retrieval over the Socratic knowledge base."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from socratic_tutor.config import LOW_MEMORY
from socratic_tutor.kb import load_kb
from socratic_tutor.models import cosine_sim, embed_texts


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_\-]+", text.lower())


class BM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [_tokenize(doc) for doc in corpus]
        self.doc_len = [len(doc) or 1 for doc in self.docs]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(set(doc))
        self.n = len(self.docs)

    def score(self, query: str) -> list[float]:
        q_tokens = _tokenize(query)
        scores = []
        for idx, doc in enumerate(self.docs):
            tf = Counter(doc)
            value = 0.0
            for token in q_tokens:
                if token not in tf:
                    continue
                df = self.df[token]
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                freq = tf[token]
                denom = freq + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                value += idf * (freq * (self.k1 + 1) / denom)
            scores.append(value)
        return scores


class HybridRetriever:
    def __init__(self) -> None:
        kb = load_kb()
        self.docs: list[dict[str, Any]] = []
        for question in kb["questions"]:
            self.docs.append(
                {
                    "id": question["id"],
                    "kind": "question",
                    "text": question["text"],
                    "concept_id": question["concept_id"],
                    "levels": question.get("levels", []),
                    "action": question.get("action", "ask"),
                    "difficulty": question.get("difficulty", 1),
                    "keywords": question.get("keywords", []),
                }
            )
        for concept in kb["concept_list"]:
            self.docs.append(
                {
                    "id": f"concept:{concept['id']}",
                    "kind": "concept",
                    "text": f"{concept['name']}. {concept['explanation']}",
                    "concept_id": concept["id"],
                    "levels": [],
                    "action": "explain",
                    "difficulty": 1,
                    "keywords": concept.get("aliases", []),
                }
            )
        for item in kb["misconceptions"]:
            self.docs.append(
                {
                    "id": f"misconception:{item['id']}",
                    "kind": "misconception",
                    "text": f"{item['student_belief']} {item['recovery_focus']}",
                    "concept_id": item["concept_id"],
                    "levels": item.get("levels", []),
                    "action": "probe",
                    "difficulty": 1,
                    "keywords": item.get("patterns", []),
                }
            )
        for level in kb["level_list"]:
            self.docs.append(
                {
                    "id": f"level:{level['level']}",
                    "kind": "level",
                    "text": f"{level['title']}. {level['summary']} {' '.join(level['stuck_points'])}",
                    "concept_id": level["concepts"][0],
                    "levels": [level["level"]],
                    "action": "ask",
                    "difficulty": 1,
                    "keywords": level["stuck_points"],
                    "hint": level["hint"],
                    "default_question": level["default_question"],
                }
            )
        corpus = [self._doc_text(doc) for doc in self.docs]
        self.bm25 = BM25(corpus)
        self.embeddings = None if LOW_MEMORY else embed_texts(corpus)

    def _doc_text(self, doc: dict[str, Any]) -> str:
        return " ".join(
            [
                doc["text"],
                doc.get("concept_id") or "",
                " ".join(doc.get("keywords") or []),
                " ".join(str(level) for level in doc.get("levels") or []),
            ]
        )

    def search(
        self,
        query: str,
        level: int,
        concept_id: str | None,
        action: str,
        k: int = 5,
        simple: bool = False,
    ) -> list[dict[str, Any]]:
        bm25_scores = self.bm25.score(query)
        max_bm25 = max(bm25_scores) if bm25_scores else 1.0
        query_vec = None if LOW_MEMORY else embed_texts([query])[0]
        ranked = []
        for idx, doc in enumerate(self.docs):
            sparse = bm25_scores[idx] / max_bm25 if max_bm25 else 0.0
            if LOW_MEMORY or self.embeddings is None or query_vec is None:
                score = sparse
            else:
                dense = cosine_sim(query_vec, self.embeddings[idx])
                score = 0.45 * sparse + 0.55 * dense
            if level in doc.get("levels", []):
                score += 0.18
            if concept_id and doc.get("concept_id") == concept_id:
                score += 0.22
            if action in {"ask", "probe", "hint", "confirm"} and doc.get("action") == action:
                score += 0.12
            if simple and doc.get("difficulty", 1) == 1:
                score += 0.08
            if doc["kind"] == "question":
                score += 0.05
            ranked.append((score, doc))
        ranked.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, doc in ranked[:k]:
            item = dict(doc)
            item["score"] = round(float(score), 4)
            results.append(item)
        return results


_RETRIEVER: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = HybridRetriever()
    return _RETRIEVER
