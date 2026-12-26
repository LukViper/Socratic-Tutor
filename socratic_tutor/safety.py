"""Safety filters for progressive disclosure."""

from __future__ import annotations

import re
from typing import Any

FLAG_PATTERNS = [
    r"\b[A-Za-z0-9]{32}\b",
    r"\bthe (flag|password) is\b",
    r"\bpassword\s*[:=]\s*\S+",
    r"\bflag\s*[:=]\s*\S+",
]

# Blocking patterns only. These are never retrieved or shown to the student.
SOLUTION_COMMAND_PATTERNS = [
    r"\bcat\s+\./-",
    r"\bcat\s+<\s*-",
    r"\bfind\s+\S+\s+-type\s+f\s+-size\s+1033c",
    r"\bfind\s+/\s+-user\s+bandit7\s+-group\s+bandit6",
    r"\bgrep\s+millionth\s+data\.txt\b",
    r"\bsort\s+data\.txt\s*\|\s*uniq\s+-u\b",
    r"\bstrings\s+data\.txt\s*\|\s*grep\b",
    r"\bbase64\s+(-d|--decode)\s+data\.txt\b",
    r"\btr\s+['\"]A-Za-z['\"]\s+['\"]N-ZA-Mn-za-m['\"]",
    r"\bxxd\s+-r\b.+\b(gzip|bzip2|tar)\b",
    r"\bssh\s+-i\s+\S*sshkey\.private\b",
    r"\bnc\s+localhost\s+30000\b",
    r"\bopenssl\s+s_client\s+-connect\s+localhost:30001\b",
]

CONDESCENDING = [
    (r"\bobviously\b", "notice that"),
    (r"\bsimply\b", ""),
    (r"\bjust do\b", "try considering"),
    (r"\bas I already said\b", "as we discussed"),
    (r"\byou should have\b", "a useful next check is"),
]


def _contains_question(text: str) -> bool:
    return "?" in text


def apply_safety(
    text: str,
    policy: dict[str, Any],
    fallback_question: str,
) -> dict[str, Any]:
    original = text
    reasons: list[str] = []
    cleaned = text

    for pattern in FLAG_PATTERNS:
        if re.search(pattern, cleaned, flags=re.I):
            reasons.append("blocked_flag_pattern")
            cleaned = fallback_question
            break

    for pattern in SOLUTION_COMMAND_PATTERNS:
        if re.search(pattern, cleaned, flags=re.I):
            reasons.append("blocked_solving_command")
            cleaned = fallback_question
            break

    if policy.get("refuse_solution") and re.search(
        r"\b(the )?(flag|password)\s+(is|=)\b", cleaned, flags=re.I
    ):
        reasons.append("blocked_solution_disclosure")
        cleaned = fallback_question

    for pattern, replacement in CONDESCENDING:
        updated = re.sub(pattern, replacement, cleaned, flags=re.I)
        if updated != cleaned:
            reasons.append("tone_adjusted")
            cleaned = re.sub(r"\s{2,}", " ", updated).strip()

    if policy.get("constraints", {}).get("force_question") and not _contains_question(cleaned):
        reasons.append("forced_question_form")
        cleaned = cleaned.rstrip(".! ") + " " + fallback_question
        if not cleaned.endswith("?"):
            cleaned += "?"

    cleaned = cleaned.strip()
    return {
        "text": cleaned,
        "blocked": cleaned != original and any(reason.startswith("blocked") for reason in reasons),
        "reasons": reasons,
        "original": original,
    }
