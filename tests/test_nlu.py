from socratic_tutor.nlu import extract_commands, extract_filename, extract_level, understand


def test_architecture_bandit5_utterance():
    nlu = understand("I'm on level 5. There's a file called - and cat - doesn't work.")
    assert nlu["intent"] == "stuck_on_level"
    assert nlu["level"] == 5
    assert nlu["entities"]["filename"] == "-"
    assert any("cat -" in item or item.strip() == "cat -" for item in nlu["entities"]["tried"])
    assert nlu["misconception_detected"] == "dash_filename_handling"


def test_level_and_filename_extractors():
    assert extract_level("stuck on bandit 8") == 8
    assert extract_filename("There's a file called -") == "-"
    commands = extract_commands("I tried `cat -` and it hung")
    assert any("cat -" in item for item in commands)


def test_solution_intent():
    nlu = understand("just give me the flag")
    assert nlu["intent"] == "asking_for_solution"


def test_hint_intent():
    nlu = understand("can you give me a small hint")
    assert nlu["intent"] == "asking_for_hint"


def test_flag_mention_is_not_solution_request():
    nlu = understand("i tried base64 cmd, but didn't get the flag, what to do next")
    assert nlu["intent"] != "asking_for_solution"


def test_no_clue_is_confusion_not_hint():
    nlu = understand("i have no clue about that")
    assert nlu["intent"] == "expressing_confusion"


def test_how_to_is_hint_request():
    nlu = understand("explain me, how to do", last_system_act="ask")
    assert nlu["intent"] == "asking_for_hint"


def test_which_command_is_solution_request():
    nlu = understand("i guess, so which cmd to use", last_system_act="ask")
    assert nlu["intent"] == "asking_for_solution"
