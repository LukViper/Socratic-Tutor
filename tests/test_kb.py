from socratic_tutor.kb import load_kb
from socratic_tutor.safety import SOLUTION_COMMAND_PATTERNS
import re
from pathlib import Path


def test_levels_cover_bandit_0_to_15():
    kb = load_kb()
    assert set(kb["levels"]) == set(range(16))
    for level in kb["level_list"]:
        assert level["concepts"]
        assert level["default_question"].endswith("?")
        assert "hint" in level


def test_kb_has_no_solving_commands():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    kb_files = [
        "concepts.json",
        "questions.json",
        "misconceptions.json",
        "levels.json",
        "prerequisites.json",
    ]
    blob = "\n".join((data_dir / name).read_text(encoding="utf-8") for name in kb_files)
    for pattern in SOLUTION_COMMAND_PATTERNS:
        assert re.search(pattern, blob, flags=re.I) is None
    assert "the password is bandit" not in blob.lower()
    assert "the flag is" not in blob.lower()
