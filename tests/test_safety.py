from socratic_tutor.safety import apply_safety


def test_blocks_flag_pattern():
    policy = {"constraints": {"force_question": True}, "refuse_solution": False}
    result = apply_safety("The password is ABCDEFGHIJKLMNOPQRSTUVWXYZ123456", policy, "What have you tried?")
    assert result["blocked"] is True
    assert "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in result["text"]
    assert "?" in result["text"]


def test_blocks_solving_command():
    policy = {"constraints": {"force_question": True}}
    result = apply_safety("You should run cat ./- to read it.", policy, "What does a lone dash mean?")
    assert "cat ./-" not in result["text"]
    assert "?" in result["text"]


def test_refusal_wording_is_not_blocked():
    policy = {"constraints": {"force_question": True}, "refuse_solution": True}
    text = "I won't give the flag or the solving command. Is Base64 a reversible encoding?"
    result = apply_safety(text, policy, "What have you tried?")
    assert result["blocked"] is False
    assert "won't give the flag" in result["text"]


def test_forces_question_form():
    policy = {"constraints": {"force_question": True}}
    result = apply_safety("Think about stdin.", policy, "What does cat - usually mean?")
    assert "?" in result["text"]
