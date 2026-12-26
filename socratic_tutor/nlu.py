"""Natural language understanding for student utterances."""

from __future__ import annotations

import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from socratic_tutor.config import SIMILARITY_CORRECT, SIMILARITY_PARTIAL
from socratic_tutor.kb import load_kb
from socratic_tutor.models import max_similarity, nli_label

TOOLS = [
    "ssh",
    "ls",
    "cat",
    "file",
    "find",
    "grep",
    "sort",
    "uniq",
    "strings",
    "base64",
    "xxd",
    "tar",
    "gzip",
    "bzip2",
    "nc",
    "ncat",
    "netcat",
    "openssl",
    "tr",
    "mkdir",
    "pwd",
    "cd",
]

ERROR_PATTERNS = [
    r"no such file or directory",
    r"permission denied",
    r"command not found",
    r"is a directory",
    r"invalid option",
    r"connection refused",
    r"broken pipe",
]

SOLUTION_PATTERNS = [
    r"\b(give|show|tell|send|paste)\b.{0,24}\b(flag|password|solution|answer)\b",
    r"\bwhat('?s| is) the (flag|password)\b",
    r"spoil",
    r"just (give|tell|show)",
    r"full command",
    r"what (do|should) i type",
    r"which (cmd|command)",
    r"what (cmd|command)",
    r"solve (this|it) for me",
    r"paste the",
]

HINT_PATTERNS = [
    r"\bhint\b",
    r"\bnudge\b",
    r"tiny help",
    r"\b(give|need|want|get)\b.{0,16}\bclue\b",
    r"what (should|do) i do next",
    r"what to do next",
    r"tell me what to do",
    r"how to do",
    r"how (do|should|can) i",
    r"explain( me)?",
    r"how does this work",
]
CONFUSION_PATTERNS = [
    r"don'?t understand",
    r"\bconfused\b",
    r"\blost\b",
    r"no idea",
    r"no clue",
    r"don'?t know",
    r"do not know",
    r"what does that mean",
    r"makes no sense",
    r"don'?t get it",
]
STUCK_PATTERNS = [r"\bstuck\b", r"can'?t (solve|find|read)", r"doesn'?t work", r"not working"]
COMMAND_OUTPUT_PATTERNS = [
    r"\bi (ran|typed|tried)\b",
    r"\bgot\b.+\b(error|denied|garbage)\b",
    r"permission denied",
    r"no such file",
    r"shows nothing",
    r"hung",
    r"garbage",
]


class IntentClassifier:
    def __init__(self) -> None:
        examples = load_kb()["intents_train"]
        texts = [row["text"] for row in examples]
        labels = [row["intent"] for row in examples]
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True),
                ),
                (
                    "clf",
                    LogisticRegression(max_iter=400, class_weight="balanced"),
                ),
            ]
        )
        self.pipeline.fit(texts, labels)

    def predict(self, text: str) -> tuple[str, float]:
        proba = self.pipeline.predict_proba([text])[0]
        idx = int(proba.argmax())
        label = str(self.pipeline.classes_[idx])
        return label, float(proba[idx])


_CLASSIFIER: IntentClassifier | None = None


def get_classifier() -> IntentClassifier:
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = IntentClassifier()
    return _CLASSIFIER


def _matches(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, flags=re.I) for pattern in patterns)


def classify_intent(text: str, last_system_act: str | None = None) -> tuple[str, float]:
    lowered = text.lower().strip()
    if _matches(lowered, SOLUTION_PATTERNS):
        return "asking_for_solution", 0.99
    if _matches(lowered, COMMAND_OUTPUT_PATTERNS):
        return "reporting_command_output", 0.9
    if _matches(lowered, HINT_PATTERNS):
        return "asking_for_hint", 0.97
    if _matches(lowered, CONFUSION_PATTERNS):
        return "expressing_confusion", 0.95
    if _matches(lowered, CONFUSION_PATTERNS):
        return "expressing_confusion", 0.95
    if _matches(lowered, STUCK_PATTERNS) or re.search(r"\b(level|bandit)\s*\d+", lowered):
        predicted, score = get_classifier().predict(text)
        if predicted in {"asking_for_solution", "asking_for_hint", "expressing_confusion"}:
            return predicted, score
        return "stuck_on_level", max(score, 0.86)

    predicted, score = get_classifier().predict(text)
    help_like = _matches(lowered, HINT_PATTERNS + SOLUTION_PATTERNS + CONFUSION_PATTERNS)
    if (
        last_system_act in {"ask", "probe", "soften", "hint"}
        and not lowered.endswith("?")
        and not help_like
    ):
        if predicted in {"off_topic", "stuck_on_level", "asking_for_hint"} and len(lowered.split()) <= 18:
            return "providing_answer", max(score, 0.7)
    return predicted, score


def extract_level(text: str) -> int | None:
    match = re.search(r"\b(?:level|bandit)\s*(\d{1,2})\b", text, flags=re.I)
    if match:
        value = int(match.group(1))
        if 0 <= value <= 15:
            return value
    return None


def extract_filename(text: str) -> str | None:
    patterns = [
        r"file(?:name)?\s+(?:called|named)\s+[`'\"]?([^\s`'\"]+)[`'\"]?",
        r"named\s+[`'\"]([^`'\"]+)[`'\"]",
        r"called\s+[`'\"]([^`'\"]+)[`'\"]",
        r"file\s+[`'\"]([^`'\"]+)[`'\"]",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            return match.group(1)
    if re.search(r"\bfile called -\b|\bfilename -\b|\bcalled -\b", text, flags=re.I):
        return "-"
    quoted = re.findall(r"[`'\"]([^`'\"]+)[`'\"]", text)
    for item in quoted:
        if item and item.lower() not in TOOLS and " " not in item[:1]:
            if item in {"-"} or item.startswith(".") or " " in item:
                return item
    return None


def extract_commands(text: str) -> list[str]:
    found: list[str] = []
    for block in re.findall(r"`([^`]+)`", text):
        found.append(block.strip())
    for tool in TOOLS:
        pattern = rf"\b{re.escape(tool)}(?:\s+[^\s,.!?]+){{0,4}}"
        for match in re.finditer(pattern, text, flags=re.I):
            snippet = match.group(0).strip()
            if tool == "file" and not re.search(r"\bfile\s+(command|type|-)", snippet, flags=re.I):
                continue
            if snippet.lower() not in {item.lower() for item in found}:
                found.append(snippet)
    if re.search(r"\bcat\s+-", text, flags=re.I) and "cat -" not in found:
        found.append("cat -")
    return found


def extract_errors(text: str) -> list[str]:
    hits = []
    for pattern in ERROR_PATTERNS:
        match = re.search(pattern, text, flags=re.I)
        if match:
            hits.append(match.group(0))
    return hits


def extract_tools(text: str, commands: list[str]) -> list[str]:
    tools = []
    lowered = text.lower()
    for tool in TOOLS:
        if tool == "file":
            if re.search(r"\bfile\s+(command|type)\b|\b(ran|tried|used)\s+file\b|`file\b", lowered):
                tools.append(tool)
            continue
        if re.search(rf"\b{re.escape(tool)}\b", lowered):
            tools.append(tool)
    for command in commands:
        head = command.split()[0].lower()
        if head in TOOLS and head not in tools:
            tools.append(head)
    return tools


def detect_misconception(text: str, level: int | None) -> tuple[str | None, float]:
    kb = load_kb()
    lowered = text.lower()
    best_id = None
    best_score = 0.0
    for item in kb["misconceptions"]:
        score = 0.0
        if any(pattern.lower() in lowered for pattern in item["patterns"]):
            score += 0.55
        sim, _ = max_similarity(text, item["paraphrases"] + [item["student_belief"]])
        score += 0.45 * sim
        if level is not None and level in item.get("levels", []):
            score += 0.08
        nli = nli_label(item["student_belief"], text)
        if nli["label"] == "entailment":
            score += 0.12
        if score > best_score:
            best_score = score
            best_id = item["id"]
    if best_score >= 0.62:
        return best_id, min(best_score, 1.0)
    return None, best_score


YES_RE = re.compile(r"^(yes|yeah|yep|yup|correct|right)[.!]?$", re.I)
NO_RE = re.compile(r"^(no|nope|nah)[.!]?$", re.I)


def score_answer(text: str, concept_ids: list[str], last_question: str | None = None) -> dict[str, Any]:
    stripped = text.strip()
    if last_question and YES_RE.match(stripped):
        return {
            "semantic_score": 0.7,
            "matched_answer": last_question,
            "matched_concept": concept_ids[0] if concept_ids else None,
            "nli": {"label": "entailment", "scores": {"entailment": 0.7}},
            "quality": "partial",
            "confidence": 0.7,
        }
    if last_question and NO_RE.match(stripped):
        return {
            "semantic_score": 0.3,
            "matched_answer": last_question,
            "matched_concept": concept_ids[0] if concept_ids else None,
            "nli": {"label": "contradiction", "scores": {"contradiction": 0.7}},
            "quality": "incorrect",
            "confidence": 0.7,
        }
    kb = load_kb()
    candidates: list[str] = []
    owner: list[str] = []
    for concept_id in concept_ids:
        concept = kb["concepts"].get(concept_id)
        if not concept:
            continue
        for answer in concept["expected_answers"]:
            candidates.append(answer)
            owner.append(concept_id)
    if not candidates:
        for concept in kb["concept_list"]:
            for answer in concept["expected_answers"]:
                candidates.append(answer)
                owner.append(concept["id"])
    sim, matched = max_similarity(text, candidates)
    matched_concept = None
    if matched in candidates:
        matched_concept = owner[candidates.index(matched)]
    nli = {"label": "unknown", "scores": {}}
    if matched:
        nli = nli_label(matched, text)
    if sim >= SIMILARITY_CORRECT or (nli["label"] == "entailment" and sim >= SIMILARITY_PARTIAL):
        quality = "correct"
    elif sim >= SIMILARITY_PARTIAL or (nli["label"] == "neutral" and sim >= 0.35):
        quality = "partial"
    else:
        quality = "incorrect"
    if nli["label"] == "contradiction" and sim < SIMILARITY_CORRECT:
        quality = "incorrect"
    confidence = max(sim, nli["scores"].get("entailment", 0.0), nli["scores"].get("contradiction", 0.0))
    return {
        "semantic_score": round(float(sim), 4),
        "matched_answer": matched,
        "matched_concept": matched_concept,
        "nli": nli,
        "quality": quality,
        "confidence": round(float(confidence), 4),
    }


def understand(
    text: str,
    current_level: int | None = None,
    current_concepts: list[str] | None = None,
    last_system_act: str | None = None,
    last_question: str | None = None,
) -> dict[str, Any]:
    intent, intent_score = classify_intent(text, last_system_act=last_system_act)
    level = extract_level(text)
    if level is None:
        level = current_level
    commands = extract_commands(text)
    entities = {
        "filename": extract_filename(text),
        "tried": commands,
        "errors": extract_errors(text),
        "tools": extract_tools(text, commands),
    }
    misconception, misconception_score = detect_misconception(text, level)
    concepts = current_concepts or []
    if misconception:
        kb = load_kb()
        concept_id = kb["misconceptions_by_id"][misconception]["concept_id"]
        if concept_id not in concepts:
            concepts = [concept_id, *concepts]
    answer = score_answer(text, concepts, last_question=last_question)
    understanding = answer["quality"] if intent == "providing_answer" else "unknown"
    slots = {
        "level": level,
        "current_file": entities["filename"],
        "tried_commands": entities["tried"],
        "understanding_level": understanding,
    }
    return {
        "intent": intent,
        "intent_score": round(intent_score, 4),
        "level": level,
        "entities": entities,
        "semantic_score": answer["semantic_score"],
        "misconception_detected": misconception,
        "misconception_score": round(float(misconception_score), 4),
        "answer": answer,
        "slots": slots,
        "utterance": text,
    }
