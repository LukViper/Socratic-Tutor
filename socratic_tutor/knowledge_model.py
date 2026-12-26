"""Explicit student knowledge model."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from socratic_tutor.config import LOW_CONFIDENCE, MASTERY_KNOWN, MASTERY_MISSING
from socratic_tutor.kb import level_info, load_kb, prerequisites_of


class StudentKnowledgeModel:
    def __init__(self) -> None:
        kb = load_kb()
        self.mastery: dict[str, float] = {concept_id: 0.2 for concept_id in kb["concepts"]}
        self.misconceptions: list[str] = []
        self.confidence: float = 0.4

    def snapshot(self, level: int) -> dict[str, Any]:
        info = level_info(level)
        covered = []
        missing = []
        for concept_id in info["concepts"]:
            if self.mastery.get(concept_id, 0.0) >= MASTERY_KNOWN:
                covered.append(concept_id)
            else:
                missing.append(concept_id)
        missing = self._order_missing(missing)
        return {
            "mastery": {key: round(value, 3) for key, value in self.mastery.items()},
            "misconceptions": list(self.misconceptions),
            "confidence": round(self.confidence, 3),
            "concepts_covered": covered,
            "concepts_missing": missing,
            "low_confidence": self.confidence < LOW_CONFIDENCE,
            "level_mastery": {
                concept_id: round(self.mastery.get(concept_id, 0.0), 3) for concept_id in info["concepts"]
            },
        }

    def _order_missing(self, missing: list[str]) -> list[str]:
        ordered: list[str] = []

        def visit(concept_id: str) -> None:
            for prereq in prerequisites_of(concept_id):
                if self.mastery.get(prereq, 0.0) < MASTERY_KNOWN and prereq not in ordered:
                    visit(prereq)
                    if prereq not in ordered:
                        ordered.append(prereq)
            if concept_id not in ordered and concept_id in missing:
                ordered.append(concept_id)

        for concept_id in missing:
            visit(concept_id)
        return ordered

    def next_gap(self, level: int) -> str | None:
        missing = self.snapshot(level)["concepts_missing"]
        return missing[0] if missing else None

    def update(self, nlu: dict[str, Any], level: int) -> dict[str, Any]:
        intent = nlu.get("intent")
        tools = nlu.get("entities", {}).get("tools", [])
        tool_map = {
            "ssh": "ssh",
            "ls": "ls",
            "cat": "cat",
            "file": "file_command",
            "find": "find",
            "grep": "grep",
            "sort": "sort_uniq",
            "uniq": "sort_uniq",
            "strings": "strings",
            "base64": "base64",
            "xxd": "hexdump",
            "openssl": "tls_client",
            "nc": "localhost_tcp",
            "ncat": "localhost_tcp",
            "netcat": "localhost_tcp",
        }
        for tool in tools:
            concept_id = tool_map.get(tool)
            if concept_id:
                self.mastery[concept_id] = min(1.0, max(self.mastery[concept_id], 0.45))

        misconception = nlu.get("misconception_detected")
        if misconception and misconception not in self.misconceptions:
            self.misconceptions.append(misconception)
            concept_id = load_kb()["misconceptions_by_id"][misconception]["concept_id"]
            self.mastery[concept_id] = max(0.05, self.mastery.get(concept_id, 0.2) * 0.7)

        answer = nlu.get("answer", {})
        quality = answer.get("quality", "unknown")
        concept_id = answer.get("matched_concept")
        if intent == "providing_answer" and concept_id:
            current = self.mastery.get(concept_id, 0.2)
            if quality == "correct":
                self.mastery[concept_id] = min(1.0, current + (1.0 - current) * 0.45)
                if misconception and misconception in self.misconceptions:
                    related = load_kb()["misconceptions_by_id"][misconception]["concept_id"]
                    if related == concept_id:
                        self.misconceptions = [item for item in self.misconceptions if item != misconception]
            elif quality == "partial":
                self.mastery[concept_id] = min(1.0, current + (1.0 - current) * 0.18)
            else:
                self.mastery[concept_id] = max(0.05, current * 0.85)
            self.confidence = float(answer.get("confidence", self.confidence))
        elif intent in {"expressing_confusion", "stuck_on_level"}:
            self.confidence = min(self.confidence, 0.4)
        elif intent == "reporting_command_output":
            self.confidence = min(max(self.confidence, 0.35), 0.55)

        if answer.get("confidence") is not None and intent == "providing_answer":
            self.confidence = float(answer["confidence"])

        snap = self.snapshot(level)
        snap["updated_concept"] = concept_id
        snap["answer_quality"] = quality
        return snap

    def clone(self) -> "StudentKnowledgeModel":
        return deepcopy(self)

    def export_state(self) -> dict[str, Any]:
        return {
            "mastery": dict(self.mastery),
            "misconceptions": list(self.misconceptions),
            "confidence": self.confidence,
        }

    def load_state(self, payload: dict[str, Any] | None) -> None:
        if not payload:
            return
        for concept_id, score in (payload.get("mastery") or {}).items():
            if concept_id in self.mastery:
                self.mastery[concept_id] = float(score)
        self.misconceptions = list(payload.get("misconceptions") or [])
        if payload.get("confidence") is not None:
            self.confidence = float(payload["confidence"])
