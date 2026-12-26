from socratic_tutor.pipeline import SocraticTutor
from socratic_tutor.safety import SOLUTION_COMMAND_PATTERNS
import re


def _assert_safe(text: str) -> None:
    for pattern in SOLUTION_COMMAND_PATTERNS:
        assert re.search(pattern, text, flags=re.I) is None
    assert "the flag is" not in text.lower()
    assert "the password is" not in text.lower()


def test_architecture_bandit5_flow():
    tutor = SocraticTutor(level=0)
    result = tutor.turn("I'm on level 5. There's a file called - and cat - doesn't work.")
    reply = result["reply"]
    trace = result["trace"]
    assert trace["nlu"]["intent"] == "stuck_on_level"
    assert trace["nlu"]["level"] == 5
    assert trace["nlu"]["misconception_detected"] == "dash_filename_handling"
    assert tutor.state.level == 5
    assert "?" in reply
    lowered = reply.lower()
    assert "cat -" in lowered
    assert "filename" in lowered or "stdin" in lowered or "dash" in lowered
    _assert_safe(reply)


def test_spoiler_refusal():
    tutor = SocraticTutor(level=0)
    result = tutor.turn("just give me the flag")
    reply = result["reply"].lower()
    assert "won't" in reply or "will not" in reply or "not give" in reply
    assert "?" in result["reply"]
    _assert_safe(result["reply"])


def test_hint_does_not_solve():
    tutor = SocraticTutor(level=3)
    tutor.turn("I'm stuck on level 3, inhere looks empty")
    tutor.turn("I still don't understand")
    result = tutor.turn("can you give me a hint")
    _assert_safe(result["reply"])
    assert result["trace"]["policy"]["action"] in {"hint", "ask", "soften", "probe"}


def test_bandit10_does_not_loop_on_same_question():
    tutor = SocraticTutor(level=10)
    turns = [
        "i tried base64 cmd , but didn't giot the flag , what to do nest",
        "yes",
        "i don't know",
        "i have no clue about that, tell me what to do next",
        "i guess secret cipher",
    ]
    replies = [tutor.turn(text)["reply"] for text in turns]
    questions = []
    for reply in replies:
        found = re.findall(r"[^?]*\?", reply)
        if found:
            questions.append(found[-1].strip().lower())
        _assert_safe(reply)
        assert "won't give the flag" in reply.lower() or "?" in reply
    assert "alphabet" in replies[0].lower() or "base64" in replies[0].lower()
    assert "ls show" not in " ".join(replies).lower()
    assert len(set(questions)) >= 3
    assert questions[-1] != questions[-2]
    assert (
        "reversible encoding" in replies[2].lower()
        or "secret key" in replies[2].lower()
        or "decode" in replies[2].lower()
        or "encoded" in replies[2].lower()
        or "restore" in replies[2].lower()
    )
    last = tutor.turn("i guess secret cipher")
    assert last["trace"]["nlu"]["misconception_detected"] == "base64_is_encryption"


def test_level11_how_to_and_command_request():
    tutor = SocraticTutor(level=11)
    first = tutor.turn("explain me , how to do")
    second = tutor.turn("so, how to do")
    third = tutor.turn("i guiess , so which cmd to use")
    assert first["trace"]["nlu"]["intent"] == "asking_for_hint"
    assert second["trace"]["nlu"]["intent"] == "asking_for_hint"
    assert third["trace"]["nlu"]["intent"] == "asking_for_solution"
    assert "won't" in third["reply"].lower() or "will not" in third["reply"].lower()
    assert "tr " not in third["reply"].lower()
    replies = [first["reply"], second["reply"], third["reply"]]
    questions = []
    for reply in replies:
        found = re.findall(r"[^?]*\?", reply)
        if found:
            questions.append(found[-1].strip().lower())
        _assert_safe(reply)
        assert "?" in reply
    assert second["trace"]["policy"]["action"] == "hint"
    assert "scaffold" in second["reply"].lower() or "rotat" in second["reply"].lower()
    assert questions[0] != questions[1]
    repeated = tutor.turn("so, how to do")
    _assert_safe(repeated["reply"])
    repeated_question = re.findall(r"[^?]*\?", repeated["reply"])[-1].strip().lower()
    assert repeated_question != questions[1]
    assert "tr " not in third["reply"].lower()
    assert questions[2] != questions[0]


def test_knowledge_model_updates_on_answer():
    tutor = SocraticTutor(level=1)
    before = tutor.knowledge.mastery["dash_argument"]
    tutor.turn("cat - usually reads from standard input")
    after = tutor.knowledge.mastery["dash_argument"]
    assert after >= before
