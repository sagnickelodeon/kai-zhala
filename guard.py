"""Password gate and usage caps.

Constant-time compare. 5 bad attempts blocks the session, 30 across all sessions within
15 min pauses logins for 15 min. Not keyed on IP, st.context.ip_address can be spoofed.

Caps: tutor replies per day (all users) and per session.
"""
import hmac
import threading
import time
from collections import deque

import streamlit as st

from config import (
    ADMIN_PASSWORD,
    ALLOW_NO_PASSWORD,
    APP_PASSWORD,
    DAILY_MESSAGE_LIMIT,
    SESSION_MESSAGE_LIMIT,
    today_local,
)

SESSION_MAX_ATTEMPTS = 5
GLOBAL_WINDOW_S = 15 * 60
GLOBAL_MAX_FAILURES = 30
GLOBAL_LOCKOUT_S = 15 * 60


@st.cache_resource
def _shared_state() -> dict:
    """Process-wide, shared by all sessions."""
    return {
        "lock": threading.Lock(),
        "failures": deque(),
        "locked_until": 0.0,
        "day": today_local(),
        "replies_today": 0,
    }


# --- Password ------------------------------------------------------------------
def _global_lock_remaining() -> int:
    s = _shared_state()
    with s["lock"]:
        return max(0, int(s["locked_until"] - time.time()))


def _record_failure():
    s = _shared_state()
    now = time.time()
    with s["lock"]:
        s["failures"].append(now)
        while s["failures"] and now - s["failures"][0] > GLOBAL_WINDOW_S:
            s["failures"].popleft()
        if len(s["failures"]) >= GLOBAL_MAX_FAILURES:
            s["locked_until"] = now + GLOBAL_LOCKOUT_S
            s["failures"].clear()


def _matches(given: str, expected: str) -> bool:
    return bool(expected) and hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def _admin_enabled() -> bool:
    return bool(ADMIN_PASSWORD) and ADMIN_PASSWORD != APP_PASSWORD


def is_admin() -> bool:
    """Logged in with ADMIN_PASSWORD, or local dev with no passwords set."""
    if not APP_PASSWORD and ALLOW_NO_PASSWORD:
        return True
    return bool(st.session_state.get("is_admin"))


def require_password():
    """st.stop()s until this session is logged in."""
    if st.session_state.get("authenticated"):
        return
    if not APP_PASSWORD:
        if ALLOW_NO_PASSWORD:
            return
        st.error(
            "This app is locked because no password is set. "
            "Add `APP_PASSWORD` to the app's secrets (or `secret.env` locally)."
        )
        st.stop()

    attempts = st.session_state.get("login_attempts", 0)
    with st.container(border=True):
        st.markdown("#### 🔐 Friends only")
        st.write("Hey! This one's just for friends. Pop in the password I sent you and you're in.")

        if attempts >= SESSION_MAX_ATTEMPTS:
            st.error("Too many wrong tries. Ping me for the password and refresh the page to try again.")
            st.stop()
        remaining = _global_lock_remaining()
        if remaining:
            st.warning(f"Logins are paused for a bit (too many wrong tries). Try again in {remaining // 60 + 1} min.")
            st.stop()

        with st.form("login", clear_on_submit=True, border=False):
            password = st.text_input("Password", type="password", label_visibility="collapsed",
                                     placeholder="Password")
            submitted = st.form_submit_button("Let me in", type="primary")

        if submitted:
            is_admin_login = _admin_enabled() and _matches(password, ADMIN_PASSWORD)
            if is_admin_login or _matches(password, APP_PASSWORD):
                st.session_state.authenticated = True
                st.session_state.is_admin = is_admin_login
                st.session_state.pop("login_attempts", None)
                st.rerun()
            st.session_state.login_attempts = attempts + 1
            _record_failure()
            time.sleep(1.5)  # slow down guessing
            left = SESSION_MAX_ATTEMPTS - st.session_state.login_attempts
            if left <= 0:
                st.rerun()  # show the lockout message instead of the form
            st.error(f"Hmm, that's not it. {left} {'try' if left == 1 else 'tries'} left.")
    st.stop()


# --- Usage caps ----------------------------------------------------------------
def try_consume_reply() -> str | None:
    """Count one reply against the caps. Returns a user-facing message if a cap is hit."""
    used = st.session_state.get("replies_this_session", 0)
    if used >= SESSION_MESSAGE_LIMIT:
        return (f"Phew, that's {SESSION_MESSAGE_LIMIT} message{'s' if SESSION_MESSAGE_LIMIT != 1 else ''} in one session! "
                "Start a new session from the sidebar to keep going.")
    s = _shared_state()
    with s["lock"]:
        if s["day"] != today_local():  # resets at midnight IST, not server (utc) midnight
            s["day"], s["replies_today"] = today_local(), 0
        if s["replies_today"] >= DAILY_MESSAGE_LIMIT:
            return "The tutor has hit its daily limit (I keep a cap to avoid surprise bills). Come back tomorrow!"
        s["replies_today"] += 1
    st.session_state.replies_this_session = used + 1
    return None
