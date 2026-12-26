"""Account registration and login with hashed passwords."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Any

from socratic_tutor.storage import (
    create_user,
    get_user_by_username,
    touch_login,
)

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,32}$")
PBKDF2_ROUNDS = 200_000


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ROUNDS,
    ).hex()


def validate_credentials(username: str, password: str) -> str | None:
    if not USERNAME_RE.match(username or ""):
        return "Handle must be 3-32 letters, numbers, or underscores."
    if len(password or "") < 8:
        return "Password must be at least 8 characters."
    return None


def register_user(username: str, password: str) -> dict[str, Any]:
    username = (username or "").strip()
    error = validate_credentials(username, password)
    if error:
        return {"ok": False, "error": error}
    if get_user_by_username(username):
        return {"ok": False, "error": "That handle is already registered."}
    salt = secrets.token_hex(16)
    user_id = create_user(username, salt, _hash_password(password, salt))
    return {"ok": True, "user": {"id": user_id, "username": username}}


def login_user(username: str, password: str) -> dict[str, Any]:
    username = (username or "").strip()
    user = get_user_by_username(username)
    if not user:
        return {"ok": False, "error": "Unknown handle or password."}
    expected = user["password_hash"]
    actual = _hash_password(password or "", user["salt"])
    if not hmac.compare_digest(expected, actual):
        return {"ok": False, "error": "Unknown handle or password."}
    touch_login(int(user["id"]))
    return {"ok": True, "user": {"id": int(user["id"]), "username": user["username"]}}
