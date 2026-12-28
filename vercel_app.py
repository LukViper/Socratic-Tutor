"""ASGI entrypoint so Vercel can serve the Streamlit tutor."""

import streamlit as st

app = st.App("app.py")
