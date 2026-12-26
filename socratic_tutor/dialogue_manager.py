"""Rule-based Socratic dialogue policy."""

from __future__ import annotations

from typing import Any

from socratic_tutor.config import HINT_AFTER_PROBES
from socratic_tutor.kb import level_info, load_kb


FRUSTRATION_MARKERS = ("frustrated", "annoyed", "this is stupid", "i give up", "hate this")


def decide_action(
    nlu: dict[str, Any],
    state: dict[str, Any],
    knowledge: dict[str, Any],
) -> dict[str, Any]:
    intent = nlu.get("intent")
    utterance = (nlu.get("utterance") or "").lower()
    level = int(state.get("level", 0))
    info = level_info(level)
    missing = knowledge.get("concepts_missing") or []
    level_concepts = list(info["concepts"])
    gap = next((item for item in level_concepts if item in missing), None) or (missing[0] if missing else None)
    current_goal = str(state.get("current_goal") or "")
    if current_goal.startswith("repair_"):
        gap = current_goal.removeprefix("repair_")
    tool_map = {
        "base64": "base64",
        "file": "file_command",
        "cat": "cat",
        "find": "find",
        "grep": "grep",
        "strings": "strings",
        "ssh": "ssh",
        "ls": "ls",
    }
    for tool in nlu.get("entities", {}).get("tools") or []:
        concept_id = tool_map.get(tool)
        if concept_id in level_concepts:
            gap = concept_id
            break
    low_confidence = bool(knowledge.get("low_confidence"))
    misconception = nlu.get("misconception_detected")
    quality = nlu.get("answer", {}).get("quality")
    attempts = int(state.get("attempts", 0))
    probes = int(state.get("probes", 0))

    action = "ask"
    reason = "default_ask"
    target_concept = gap or (info["concepts"][0] if info["concepts"] else None)
    refuse_solution = False
    soften = False

    if any(marker in utterance for marker in FRUSTRATION_MARKERS):
        action = "soften"
        reason = "frustration"
        soften = True
    elif intent == "asking_for_solution":
        action = "ask"
        reason = "refuse_solution"
        refuse_solution = True
    elif intent == "off_topic":
        action = "ask"
        reason = "redirect_off_topic"
        target_concept = gap or target_concept
    elif intent == "asking_for_hint":
        if probes >= 1 or attempts >= 1 or state.get("hints_given", 0) > 0 or state.get("asked_questions"):
            action = "hint"
            reason = "hint_after_effort"
        else:
            action = "ask"
            reason = "hint_deferred_to_question"
    elif intent == "providing_answer":
        if quality == "correct" and not misconception:
            if missing and len(missing) > 1:
                action = "advance"
                reason = "correct_advance"
                target_concept = missing[1] if missing[0] == nlu.get("answer", {}).get("matched_concept") else missing[0]
            elif not missing:
                action = "summarize"
                reason = "level_concepts_covered"
            else:
                action = "confirm"
                reason = "correct_confirm"
                target_concept = nlu.get("answer", {}).get("matched_concept") or gap
        elif misconception or quality == "incorrect":
            action = "probe"
            reason = "repair_misconception_or_incorrect"
            if misconception:
                target_concept = load_kb()["misconceptions_by_id"][misconception]["concept_id"]
        else:
            action = "probe"
            reason = "partial_answer"
            target_concept = nlu.get("answer", {}).get("matched_concept") or gap
    elif intent == "reporting_command_output":
        action = "probe" if misconception else "ask"
        reason = "diagnose_command_output"
        if misconception:
            target_concept = load_kb()["misconceptions_by_id"][misconception]["concept_id"]
    elif intent == "stuck_on_level":
        if misconception:
            action = "ask"
            reason = "stuck_with_misconception"
            target_concept = load_kb()["misconceptions_by_id"][misconception]["concept_id"]
        elif gap:
            action = "ask"
            reason = "stuck_missing_prerequisite_or_concept"
            target_concept = gap
        else:
            action = "summarize"
            reason = "stuck_but_concepts_known"
    elif intent == "expressing_confusion" or (low_confidence and intent == "providing_answer"):
        if attempts >= 2 or len(state.get("asked_questions") or []) >= 2:
            action = "hint"
            reason = "confusion_after_repeated_questions"
        else:
            action = "soften"
            reason = "confusion_or_low_confidence"
            soften = True

    if misconception and action in {"ask", "probe", "soften"}:
        target_concept = load_kb()["misconceptions_by_id"][misconception]["concept_id"]

    if action == "advance" and not target_concept:
        action = "summarize"

    return {
        "action": action,
        "reason": reason,
        "target_concept": target_concept,
        "refuse_solution": refuse_solution,
        "soften": soften,
        "simple": soften or low_confidence,
        "constraints": {
            "progressive_disclosure": True,
            "force_question": action in {"ask", "probe", "soften", "hint", "confirm"},
            "allow_hint": action == "hint",
        },
    }
