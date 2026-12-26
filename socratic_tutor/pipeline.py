"""End-to-end Socratic tutor pipeline."""

from __future__ import annotations

from typing import Any

from socratic_tutor.dialogue_manager import decide_action
from socratic_tutor.dst import DialogueState, append_system_turn, initial_state, update_state
from socratic_tutor.generation import generate_response
from socratic_tutor.kb import level_info
from socratic_tutor.knowledge_model import StudentKnowledgeModel
from socratic_tutor.nlu import understand
from socratic_tutor.retrieval import get_retriever
from socratic_tutor.safety import apply_safety


class SocraticTutor:
    def __init__(self, level: int = 0) -> None:
        self.state = initial_state(level)
        self.knowledge = StudentKnowledgeModel()
        self.last_trace: dict[str, Any] = {}

    def reset(self, level: int = 0) -> None:
        self.state = initial_state(level)
        self.knowledge = StudentKnowledgeModel()
        self.last_trace = {}

    def set_level(self, level: int) -> None:
        self.state = initial_state(level)

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state.to_dict(),
            "knowledge": self.knowledge.snapshot(self.state.level),
            "trace": self.last_trace,
        }

    def export_progress(self) -> dict[str, Any]:
        return {
            "level": self.state.level,
            "state": self.state.to_dict(),
            "knowledge": self.knowledge.export_state(),
            "trace": self.last_trace,
        }

    def load_progress(self, payload: dict[str, Any] | None) -> None:
        if not payload:
            return
        if payload.get("state"):
            self.state = DialogueState.from_dict(payload["state"])
        elif payload.get("level") is not None:
            self.state = initial_state(int(payload["level"]))
        self.knowledge.load_state(payload.get("knowledge"))
        self.last_trace = dict(payload.get("trace") or {})

    def turn(self, utterance: str) -> dict[str, Any]:
        nlu = understand(
            utterance,
            current_level=self.state.level,
            current_concepts=level_info(self.state.level)["concepts"],
            last_system_act=self.state.last_system_act,
            last_question=self.state.last_question,
        )
        level = nlu.get("level") if nlu.get("level") is not None else self.state.level
        knowledge_snap = self.knowledge.update(nlu, int(level))
        self.state = update_state(self.state, nlu, knowledge_snap)
        policy = decide_action(nlu, self.state.to_dict(), knowledge_snap)
        query_parts = [
            utterance,
            policy.get("target_concept") or "",
            nlu.get("misconception_detected") or "",
            " ".join(nlu.get("entities", {}).get("tried") or []),
            level_info(self.state.level)["goal"],
        ]
        retrieved = get_retriever().search(
            query=" ".join(query_parts),
            level=self.state.level,
            concept_id=policy.get("target_concept"),
            action=policy["action"],
            simple=bool(policy.get("simple")),
        )
        draft = generate_response(
            nlu,
            policy,
            retrieved,
            knowledge_snap,
            self.state.level,
            asked_questions=self.state.asked_questions,
            last_question=self.state.last_question,
        )
        fallback = level_info(self.state.level)["simple_question" if policy.get("simple") else "default_question"]
        safe = apply_safety(draft, policy, fallback)
        reply = safe["text"]
        if policy["action"] == "probe":
            self.state.probes += 1
        if policy["action"] == "hint":
            self.state.hints_given += 1
        self.state = append_system_turn(self.state, reply, policy["action"])
        self.last_trace = {
            "nlu": nlu,
            "state": self.state.to_dict(),
            "knowledge": knowledge_snap,
            "policy": policy,
            "retrieved": retrieved,
            "draft": draft,
            "safety": safe,
            "reply": reply,
        }
        return {"reply": reply, "trace": self.last_trace}
