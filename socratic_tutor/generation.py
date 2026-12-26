"""Template-based Socratic response generation."""

from __future__ import annotations

from typing import Any

from socratic_tutor.kb import concept, level_info, load_kb


ACKS = {
    "stuck_on_level": "I see where this level is snagging.",
    "asking_for_hint": "I can nudge without giving the solution.",
    "providing_answer": "Thanks, that helps me see your current understanding.",
    "expressing_confusion": "That's okay — this idea is new for a lot of people.",
    "reporting_command_output": "That output is a useful clue.",
    "asking_for_solution": "I won't give the flag or the solving command.",
    "off_topic": "Let's stay with the Bandit level for now.",
}


def _normalize_question(text: str) -> str:
    return " ".join((text or "").lower().split())


def _question_difficulty(text: str, level: int) -> int:
    info = level_info(level)
    key = _normalize_question(text)
    if key == _normalize_question(info["simple_question"]):
        return 1
    if key == _normalize_question(info["default_question"]):
        return 2
    for question in load_kb()["questions"]:
        if _normalize_question(question["text"]) == key:
            return int(question.get("difficulty", 1))
    return 1


def _pick_question(
    retrieved: list[dict[str, Any]],
    policy: dict[str, Any],
    level: int,
    asked_questions: list[str] | None = None,
    last_question: str = "",
) -> str:
    info = level_info(level)
    asked = {_normalize_question(item) for item in (asked_questions or [])}
    if last_question:
        asked.add(_normalize_question(last_question))
    preferred = [info["simple_question"], info["default_question"]]
    if not policy.get("simple"):
        preferred = [info["default_question"], info["simple_question"]]

    candidates: list[str] = []
    target = policy.get("target_concept")
    for item in retrieved:
        if item.get("kind") == "question" and item.get("text"):
            if item.get("id") == "q_simple_stuck":
                continue
            if target and item.get("concept_id") not in {target, None}:
                continue
            if policy.get("simple") and item.get("difficulty", 1) > 1:
                continue
            candidates.append(item["text"])
    candidates.extend(preferred)
    kb = load_kb()
    target = policy.get("target_concept")
    for question in kb["questions"]:
        if target and question.get("concept_id") != target:
            continue
        if question.get("id") == "q_simple_stuck":
            continue
        if level not in question.get("levels", []) and question.get("levels"):
            continue
        candidates.append(question["text"])

    unused: list[tuple[str, int]] = []
    seen: set[str] = set()
    for index, text in enumerate(candidates):
        key = _normalize_question(text)
        if not key or key in seen or "?" not in text:
            continue
        seen.add(key)
        if key not in asked:
            unused.append((text, index))
    if not unused:
        return "What part of this still feels unclear?"
    move_forward = bool(asked) and (
        policy.get("action") == "hint" or policy.get("refuse_solution")
    )
    if move_forward:
        unused.sort(
            key=lambda item: (_question_difficulty(item[0], level), item[1]),
            reverse=True,
        )
    return unused[0][0]


def generate_response(
    nlu: dict[str, Any],
    policy: dict[str, Any],
    retrieved: list[dict[str, Any]],
    knowledge: dict[str, Any],
    level: int,
    asked_questions: list[str] | None = None,
    last_question: str = "",
) -> str:
    info = level_info(level)
    intent = nlu.get("intent", "stuck_on_level")
    ack = ACKS.get(intent, "Let's think this through.")
    question = _pick_question(retrieved, policy, level, asked_questions, last_question)
    target = policy.get("target_concept")
    concept_name = concept(target)["name"] if target and concept(target) else "the next idea"
    misconception_id = nlu.get("misconception_detected")
    misconception = load_kb()["misconceptions_by_id"].get(misconception_id) if misconception_id else None

    if policy.get("refuse_solution"):
        scaffold = ""
        if asked_questions:
            hint = info["hint"].rstrip()
            if hint and hint[-1] not in ".!?":
                hint += "."
            scaffold = f" A small scaffold: {hint}"
        return (
            f"{ack} I can help you reason about {concept_name}.{scaffold} "
            f"{question}"
        )

    dash_question = "Before we fix it — do you know what cat - normally means when you don't give it a filename?"
    if (
        misconception
        and misconception["id"] in {"dash_filename_handling", "dash_as_stdin"}
        and _normalize_question(dash_question) not in {_normalize_question(item) for item in (asked_questions or [])}
        and _normalize_question(dash_question) != _normalize_question(last_question)
    ):
        return (
            "Ah, I see the problem. The shell treats a single dash in a special way. "
            f"{dash_question}"
        )

    action = policy.get("action")
    if action == "soften":
        simple_q = question if policy.get("simple") else info["simple_question"]
        if misconception:
            simple_q = question
        return (
            f"{ack} We'll slow down and look at one small piece: {concept_name}. "
            f"{simple_q}"
        )
    if action == "hint":
        hint = info["hint"]
        for item in retrieved:
            if item.get("kind") == "level" and item.get("hint"):
                hint = item["hint"]
                break
            if item.get("action") == "hint":
                hint = item["text"]
                break
        hint = hint.rstrip()
        if hint and hint[-1] not in ".!?":
            hint += "."
        follow = question if "?" in question else "What part of this still feels unclear?"
        if follow and not follow.endswith("?"):
            follow += "?"
        return f"{ack} A small scaffold: {hint} {follow}"
    if action == "confirm":
        return (
            f"{ack} That matches {concept_name}. "
            f"Can you connect it to what you still need to do on this level?"
        )
    if action == "advance":
        return (
            f"Good, that concept is in place. Next let's look at {concept_name}. "
            f"{question}"
        )
    if action == "summarize":
        covered = ", ".join(knowledge.get("concepts_covered") or ["the basics so far"])
        missing = ", ".join(knowledge.get("concepts_missing") or ["nothing major"])
        return (
            f"Here is where you are on level {level}: you seem comfortable with {covered}. "
            f"The remaining gap looks like {missing}. {question}"
        )
    if action == "probe":
        return f"{ack} Let's look a little closer. {question}"

    return f"{ack} {question}"
