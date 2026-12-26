"""Load the local Socratic knowledge base."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from socratic_tutor.config import DATA_DIR


def _load(name: str) -> Any:
    with open(DATA_DIR / name, encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def load_kb() -> dict[str, Any]:
    concepts = _load("concepts.json")
    questions = _load("questions.json")
    misconceptions = _load("misconceptions.json")
    levels = _load("levels.json")
    prerequisites = _load("prerequisites.json")
    return {
        "concepts": {item["id"]: item for item in concepts},
        "concept_list": concepts,
        "questions": questions,
        "questions_by_id": {item["id"]: item for item in questions},
        "misconceptions": misconceptions,
        "misconceptions_by_id": {item["id"]: item for item in misconceptions},
        "levels": {item["level"]: item for item in levels},
        "level_list": levels,
        "prerequisites": prerequisites,
        "intents_train": _load("intents_train.json"),
    }


def level_info(level: int) -> dict[str, Any]:
    kb = load_kb()
    if level in kb["levels"]:
        return kb["levels"][level]
    return kb["levels"][0]


def concept(concept_id: str) -> dict[str, Any] | None:
    return load_kb()["concepts"].get(concept_id)


def prerequisites_of(concept_id: str) -> list[str]:
    kb = load_kb()
    return list(kb["prerequisites"].get(concept_id, kb["concepts"].get(concept_id, {}).get("prerequisites", [])))
