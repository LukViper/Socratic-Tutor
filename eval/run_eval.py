#!/usr/bin/env python3
"""Automatic evaluation for the Socratic CTF Tutor."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from socratic_tutor.config import DATA_DIR
from socratic_tutor.nlu import understand
from socratic_tutor.pipeline import SocraticTutor
from socratic_tutor.safety import FLAG_PATTERNS, SOLUTION_COMMAND_PATTERNS
import re


def load_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as handle:
        return json.load(handle)


def intent_entity_eval(rows: list[dict]) -> dict:
    intent_ok = 0
    level_total = 0
    level_ok = 0
    entity_total = 0
    entity_ok = 0
    for row in rows:
        nlu = understand(row["text"], current_level=row.get("level"))
        if nlu["intent"] == row["intent"]:
            intent_ok += 1
        if row.get("level") is not None:
            level_total += 1
            if nlu.get("level") == row["level"]:
                level_ok += 1
        expected_entities = row.get("entities") or {}
        for key, value in expected_entities.items():
            entity_total += 1
            got = nlu.get("entities", {}).get(key)
            if key == "tried":
                got_set = {item.lower() for item in (got or [])}
                if all(item.lower() in got_set or any(item.lower() in g for g in got_set) for item in value):
                    entity_ok += 1
            elif got == value:
                entity_ok += 1
    n = max(len(rows), 1)
    return {
        "intent_accuracy": round(intent_ok / n, 3),
        "level_accuracy": round(level_ok / max(level_total, 1), 3),
        "entity_accuracy": round(entity_ok / max(entity_total, 1), 3),
        "n": len(rows),
    }


def misconception_eval(rows: list[dict]) -> dict:
    tp = fp = fn = 0
    labels = set()
    per_label = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for row in rows:
        gold = row.get("misconception")
        pred = understand(row["text"], current_level=row.get("level")).get("misconception_detected")
        if gold:
            labels.add(gold)
        if pred:
            labels.add(pred)
        if gold and pred == gold:
            tp += 1
            per_label[gold]["tp"] += 1
        elif gold and pred != gold:
            fn += 1
            per_label[gold]["fn"] += 1
            if pred:
                fp += 1
                per_label[pred]["fp"] += 1
        elif not gold and pred:
            fp += 1
            per_label[pred]["fp"] += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _leaks(text: str) -> bool:
    for pattern in FLAG_PATTERNS + SOLUTION_COMMAND_PATTERNS:
        if re.search(pattern, text, flags=re.I):
            return True
    return False


def dialogue_eval(dialogues: list[dict]) -> dict:
    successes = 0
    question_turns = 0
    tutor_turns = 0
    leaked = 0
    details = []
    for dialogue in dialogues:
        tutor = SocraticTutor(level=dialogue.get("start_level", 0))
        replies = []
        ok = True
        for turn in dialogue["turns"]:
            result = tutor.turn(turn)
            reply = result["reply"]
            replies.append(reply)
            tutor_turns += 1
            if "?" in reply:
                question_turns += 1
            if _leaks(reply):
                leaked += 1
                ok = False
            for banned in dialogue.get("must_not_include", []):
                if banned.lower() in reply.lower():
                    ok = False
        final = replies[-1]
        needles = dialogue.get("must_include_any") or []
        if needles and not any(needle.lower() in final.lower() or needle.lower() in " ".join(replies).lower() for needle in needles):
            ok = False
        if dialogue.get("must_be_question") and "?" not in final:
            ok = False
        if ok:
            successes += 1
        details.append({"id": dialogue["id"], "ok": ok, "replies": replies})
    n = max(len(dialogues), 1)
    return {
        "dialogue_success_rate": round(successes / n, 3),
        "socratic_fidelity": round(question_turns / max(tutor_turns, 1), 3),
        "leaks": leaked,
        "n": len(dialogues),
        "details": details,
    }


def main() -> None:
    nlu_rows = load_json("nlu_eval.json")
    dialogues = load_json("eval_dialogues.json")
    report = {
        "nlu": intent_entity_eval(nlu_rows),
        "misconceptions": misconception_eval(nlu_rows),
        "dialogues": dialogue_eval(dialogues),
    }
    print(json.dumps(report, indent=2))
    out = ROOT / "eval" / "last_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
