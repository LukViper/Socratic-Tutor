from pathlib import Path

from socratic_tutor import auth, storage
from socratic_tutor.pipeline import SocraticTutor


def test_register_login_and_progress_roundtrip(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "tutor.db"
    monkeypatch.setattr(storage, "DB_PATH", db_path)
    storage.init_db(db_path)

    created = auth.register_user("neo_handle", "trustno1!")
    assert created["ok"] is True
    user_id = created["user"]["id"]

    duplicate = auth.register_user("neo_handle", "trustno1!")
    assert duplicate["ok"] is False

    bad = auth.login_user("neo_handle", "wrong-password")
    assert bad["ok"] is False

    logged_in = auth.login_user("neo_handle", "trustno1!")
    assert logged_in["ok"] is True
    assert logged_in["user"]["username"] == "neo_handle"

    tutor = SocraticTutor(level=3)
    storage.save_progress(
        user_id,
        {
            "messages": [{"role": "tutor", "text": "saved"}],
            "tutor": tutor.export_progress(),
        },
        db_path=db_path,
    )
    loaded = storage.load_progress(user_id, db_path=db_path)
    assert loaded["messages"][0]["text"] == "saved"
    restored = SocraticTutor(level=0)
    restored.load_progress(loaded["tutor"])
    assert restored.state.level == 3


def test_rejects_short_password():
    result = auth.register_user("valid_user", "short")
    assert result["ok"] is False
