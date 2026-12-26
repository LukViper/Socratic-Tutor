"""Streamlit demo for the Socratic CTF Tutor."""

from __future__ import annotations

import streamlit as st

from socratic_tutor.auth import login_user, register_user
from socratic_tutor.kb import level_info
from socratic_tutor.pipeline import SocraticTutor
from socratic_tutor.storage import init_db, load_progress, save_progress

st.set_page_config(page_title="Socratic CTF Tutor", page_icon="🧭", layout="wide")

WELCOME = (
    "Hacker {handle}, you are in. Tell me which Bandit level you are on and what you have tried. "
    "I will ask questions rather than give the answer."
)


@st.cache_resource(show_spinner="Loading NLP models and knowledge base...")
def warm_models() -> bool:
    from socratic_tutor.nlu import get_classifier
    from socratic_tutor.retrieval import get_retriever

    get_classifier()
    get_retriever()
    return True


def render_mastery(level_mastery: dict[str, float]) -> None:
    if not level_mastery:
        st.caption("No concepts for this level yet.")
        return
    for concept_id, score in level_mastery.items():
        st.progress(min(max(score, 0.0), 1.0), text=f"{concept_id}: {score:.2f}")


def persist_session() -> None:
    user = st.session_state.get("user")
    tutor = st.session_state.get("tutor")
    if not user or not tutor:
        return
    save_progress(
        int(user["id"]),
        {
            "messages": st.session_state.get("messages", []),
            "tutor": tutor.export_progress(),
        },
    )


def start_user_session(user: dict) -> None:
    warm_models()
    tutor = SocraticTutor(level=0)
    saved = load_progress(int(user["id"]))
    messages = None
    if saved:
        tutor.load_progress(saved.get("tutor"))
        messages = saved.get("messages")
    st.session_state.user = user
    st.session_state.tutor = tutor
    st.session_state.messages = messages or [
        {"role": "tutor", "text": WELCOME.format(handle=user["username"])}
    ]
    st.session_state.instructor_view = False
    st.session_state.level_input = int(tutor.state.level)
    st.session_state.pending_level_sync = False


def logout() -> None:
    persist_session()
    for key in ("user", "tutor", "messages", "instructor_view", "level_input", "pending_level_sync"):
        st.session_state.pop(key, None)


def render_auth_page() -> None:
    st.title("Access Terminal")
    st.caption("Hacker, authenticate to enter the Socratic training ground.")
    st.write(
        "Register a handle or log back in. Your level, chat, and progress are stored so you can continue later."
    )

    login_tab, register_tab = st.tabs(["Log in", "Register"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Handle", key="login_handle")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Enter")
        if submitted:
            result = login_user(username, password)
            if result["ok"]:
                start_user_session(result["user"])
                st.rerun()
            st.error(result["error"])

    with register_tab:
        with st.form("register_form"):
            username = st.text_input("Choose a handle", key="register_handle")
            password = st.text_input("Choose a password", type="password", key="register_password")
            confirm = st.text_input("Confirm password", type="password", key="register_confirm")
            submitted = st.form_submit_button("Create handle")
        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                result = register_user(username, password)
                if result["ok"]:
                    start_user_session(result["user"])
                    persist_session()
                    st.rerun()
                st.error(result["error"])


def render_instructor_panel(tutor: SocraticTutor) -> None:
    st.subheader("Knowledge snapshot")
    snap = tutor.knowledge.snapshot(tutor.state.level)
    render_mastery(snap["level_mastery"])
    st.write("Missing:", ", ".join(snap["concepts_missing"]) or "none")
    st.write("Misconceptions:", ", ".join(snap["misconceptions"]) or "none")
    st.write(f"Confidence: {snap['confidence']:.2f}")
    st.subheader("Dialogue state")
    st.json(
        {
            "level": tutor.state.level,
            "goal": tutor.state.current_goal,
            "attempts": tutor.state.attempts,
            "probes": tutor.state.probes,
            "hints_given": tutor.state.hints_given,
            "last_quality": tutor.state.last_student_answer_quality,
        }
    )


def render_debug_trace(tutor: SocraticTutor) -> None:
    if not tutor.last_trace:
        st.caption("No NLP trace yet. Send a message to generate one.")
        return
    trace = tutor.last_trace
    st.markdown("**NLU**")
    st.json(trace["nlu"])
    st.markdown("**Policy**")
    st.json(trace["policy"])
    st.markdown("**Retrieved**")
    st.json(trace["retrieved"])
    st.markdown("**Safety**")
    st.json(trace["safety"])
    st.markdown("**State**")
    st.json(trace["state"])


def render_tutor_page() -> None:
    user = st.session_state.user
    tutor: SocraticTutor = st.session_state.tutor

    st.title("Socratic CTF Tutor")
    st.caption("Bandit 0–15 · guided questions, no flags, no solving commands")

    with st.sidebar:
        st.header("Session")
        st.write(f"Handle: `{user['username']}`")
        if "instructor_view" not in st.session_state:
            st.session_state.instructor_view = False
        instructor_view = st.toggle("Instructor view", key="instructor_view")
        if st.session_state.pop("pending_level_sync", False) or "level_input" not in st.session_state:
            st.session_state.level_input = int(tutor.state.level)
        level = st.number_input("Bandit level", min_value=0, max_value=15, step=1, key="level_input")
        if st.button("Set level"):
            tutor.set_level(int(level))
            st.session_state.messages.append(
                {"role": "tutor", "text": f"Working on level {int(level)}. What have you tried so far?"}
            )
            persist_session()
            st.rerun()
        if st.button("Reset session"):
            tutor.reset(int(level))
            st.session_state.messages = [
                {
                    "role": "tutor",
                    "text": "Session reset. Which level are you on, and where are you stuck?",
                }
            ]
            persist_session()
            st.rerun()
        if st.button("Log out"):
            logout()
            st.rerun()
        info = level_info(int(tutor.state.level))
        st.subheader(f"Level {info['level']}: {info['title']}")
        st.write(info["summary"])
        if instructor_view:
            render_instructor_panel(tutor)

    for message in st.session_state.messages:
        with st.chat_message("assistant" if message["role"] == "tutor" else "user"):
            st.write(message["text"])

    prompt = st.chat_input("Describe the level, a command you tried, or your current idea")
    if prompt:
        st.session_state.messages.append({"role": "student", "text": prompt})
        with st.spinner("Running the NLP pipeline..."):
            result = tutor.turn(prompt)
        st.session_state.messages.append({"role": "tutor", "text": result["reply"]})
        persist_session()
        st.session_state.pending_level_sync = True
        st.rerun()

    if st.session_state.get("instructor_view"):
        with st.expander("NLP debug trace", expanded=False):
            render_debug_trace(tutor)


def main() -> None:
    init_db()
    if not st.session_state.get("user"):
        render_auth_page()
        return
    if "tutor" not in st.session_state:
        start_user_session(st.session_state.user)
    render_tutor_page()


if __name__ == "__main__":
    main()
