"""Dialogue state tracking."""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

from socratic_tutor.config import HISTORY_TURNS
from socratic_tutor.kb import level_info


@dataclass
class DialogueState:
    platform: str = "bandit"
    level: int = 0
    current_goal: str = "connect_and_read_home_file"
    concepts_covered: list[str] = field(default_factory=list)
    concepts_missing: list[str] = field(default_factory=list)
    attempts: int = 0
    probes: int = 0
    hints_given: int = 0
    last_student_answer_quality: str = "unknown"
    last_system_act: str = ""
    last_intent: str = ""
    last_question: str = ""
    asked_questions: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DialogueState":
        known = {field.name for field in cls.__dataclass_fields__.values()}
        data = {key: value for key, value in payload.items() if key in known}
        return cls(**data)


def initial_state(level: int = 0) -> DialogueState:
    info = level_info(level)
    return DialogueState(
        level=level,
        current_goal=info["goal"],
        concepts_missing=list(info["concepts"]),
        summary=info["summary"],
    )


def _refresh_summary(state: DialogueState) -> str:
    recent = state.history[-HISTORY_TURNS:]
    bits = [f"{turn['role']}: {turn['text']}" for turn in recent]
    return " | ".join(bits)


def update_state(
    state: DialogueState,
    nlu: dict[str, Any],
    knowledge: dict[str, Any],
    system_act: str | None = None,
) -> DialogueState:
    next_state = deepcopy(state)
    if nlu.get("level") is not None:
        new_level = int(nlu["level"])
        if new_level != next_state.level:
            info = level_info(new_level)
            next_state.level = new_level
            next_state.current_goal = info["goal"]
            next_state.attempts = 0
            next_state.probes = 0
            next_state.hints_given = 0
            next_state.asked_questions = []
            next_state.last_question = ""

    misconception = nlu.get("misconception_detected")
    if misconception:
        from socratic_tutor.kb import load_kb

        concept_id = load_kb()["misconceptions_by_id"][misconception]["concept_id"]
        next_state.current_goal = f"repair_{concept_id}"

    next_state.concepts_covered = list(knowledge.get("concepts_covered", []))
    next_state.concepts_missing = list(knowledge.get("concepts_missing", []))
    next_state.last_intent = nlu.get("intent", "")
    if nlu.get("intent") == "providing_answer":
        next_state.last_student_answer_quality = nlu.get("answer", {}).get("quality", "unknown")
    elif nlu.get("intent") in {"stuck_on_level", "reporting_command_output", "expressing_confusion"}:
        next_state.attempts += 1
        next_state.last_student_answer_quality = "stuck"
    if system_act:
        next_state.last_system_act = system_act
        if system_act == "probe":
            next_state.probes += 1
        if system_act == "hint":
            next_state.hints_given += 1

    utterance = nlu.get("utterance")
    if utterance:
        next_state.history.append({"role": "student", "text": utterance})
        next_state.history = next_state.history[-HISTORY_TURNS * 2 :]
        next_state.summary = _refresh_summary(next_state)
    return next_state


def extract_question(text: str) -> str:
    if "?" not in (text or ""):
        return ""
    before = text[: text.rfind("?") + 1]
    parts = re.split(r"(?<=[.!])\s+", before)
    return parts[-1].strip()


def append_system_turn(state: DialogueState, text: str, act: str) -> DialogueState:
    next_state = deepcopy(state)
    next_state.last_system_act = act
    question = extract_question(text)
    if question:
        next_state.last_question = question
        if question not in next_state.asked_questions:
            next_state.asked_questions.append(question)
    next_state.history.append({"role": "tutor", "text": text})
    next_state.history = next_state.history[-HISTORY_TURNS * 2 :]
    next_state.summary = _refresh_summary(next_state)
    return next_state
