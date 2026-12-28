"""Kai Zhala? entry point: streamlit run main.py"""
import logging
import os
import threading
import time
import uuid
from datetime import datetime

import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

# keep top-level imports light so the login page renders right away. langchain, chromadb
# etc. take 5-10s cold, warm_up() loads them in the background
from config import ENABLE_VOICE_INPUT, GEMINI_MODEL, GEMINI_PAID_TIER, ConfigError, load_languages
from guard import is_admin, require_password, try_consume_reply

st.set_page_config(page_title="Kai Zhala?", page_icon="🦜", layout="centered")

log = logging.getLogger("kai_zhala")
AVATARS = {"user": "🙂", "assistant": "🦜"}

st.markdown(
    """
    <style>
      .kz-hero { text-align: center; padding: 0.5rem 0 1.25rem; }
      .kz-hero h1 {
        font-size: 3.2rem; line-height: 1.05; margin: 0; padding: 0;
        background: linear-gradient(90deg, #C2410C, #E11D48 55%, #7C3AED);
        -webkit-background-clip: text; background-clip: text; color: transparent;
      }
      .kz-hero .kz-dev { font-size: 1.15rem; opacity: 0.7; margin-top: 0.15rem; }
      .kz-hero .kz-sub { font-size: 1.05rem; margin-top: 0.4rem; opacity: 0.85; }
      [class*="st-key-lang_card_"] {
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        background: #FFFFFF;
      }
      [class*="st-key-lang_card_"]:hover { transform: translateY(-3px); box-shadow: 0 8px 22px rgba(194, 65, 12, 0.14); }
      .kz-native { font-family: "Baloo 2", sans-serif; font-size: 2.3rem; font-weight: 800; line-height: 1.1; }
      .kz-tagline { opacity: 0.75; margin-bottom: 0.4rem; }
      .kz-chip {
        display: inline-block; padding: 0.15rem 0.7rem; border-radius: 999px;
        background: #FFFFFF; border: 1px solid #EBD3B8; font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_hero(subtitle: str):
    st.markdown(
        f"""<div class="kz-hero">
              <h1>Kai Zhala?</h1>
              <div class="kz-dev">काय झालं?</div>
              <div class="kz-sub">{subtitle}</div>
            </div>""",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def warm_up() -> threading.Thread:
    """Once per process: preload heavy modules/resources while the visitor is on the login page."""
    def work():
        started = time.perf_counter()
        try:
            import agent, rag, voice  # noqa: F401
            from lakehouse import get_lakehouse
            get_lakehouse()
            # otherwise these land on the first session/reply. sync only hits the
            # embedding api if a rules file changed or the index is empty
            for lang in load_languages().values():
                rag.sync_language_rules(lang)
            agent.get_graph()
            agent.get_llm(GEMINI_MODEL, agent.GEMINI_THINKING_LEVEL)
            log.info("Warm-up done in %.1fs", time.perf_counter() - started)
        except Exception as exc:  # not fatal, the main thread imports these anyway
            log.warning("Warm-up failed: %s", type(exc).__name__)

    thread = threading.Thread(target=work, name="kz-warmup", daemon=True)
    add_script_run_ctx(thread, get_script_run_ctx())  # st.cache_resource needs a ctx
    thread.start()
    return thread


# --- login ---------------------------------------------------------------------
if "session" not in st.session_state:
    render_hero("Your pocket buddy for practising Marathi and German, just by chatting.")
warm_up()
require_password()

# usually already imported by warm_up()
with st.spinner("Waking up the tutor…"):
    from langchain_core.messages import AIMessage, HumanMessage

    from agent import get_graph
    from lakehouse import get_lakehouse
    from rag import sync_language_rules
    from voice import synthesize, transcribe

    lakehouse = get_lakehouse()

if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is missing from the app's secrets.")
    st.stop()

try:
    LANGUAGES = load_languages()
except ConfigError as exc:
    st.error(f"Language configuration error:\n\n{exc}")
    st.stop()


# --- helpers -------------------------------------------------------------------
def start_session(lang_key: str):
    st.session_state.session = {
        "id": str(uuid.uuid4()),
        "lang_key": lang_key,
        "started": datetime.now().strftime("%H:%M"),
    }
    st.session_state.messages = []
    st.session_state.replies_this_session = 0


def end_session():
    for key in ("session", "messages", "replies_this_session"):
        st.session_state.pop(key, None)


PRIVACY_NOTICE = """
**Quick heads-up before you start 👋**

- **I don't save your chats. At all.** Your conversation lives only in this browser tab. Refresh the page or start a new session and it's gone for good. Even I can't read it.
- To actually reply, your messages go to **Google Gemini**, and voice notes go to **Groq** to be turned into text. Spoken replies use Google's text-to-speech. They only get what's needed to answer you.
- The only thing I keep is anonymous counts, like which language is more popular or how fast replies are. Never what you said.
"""
FREE_TIER_NOTE = (
    "- One small catch: I'm on Google's free plan, which lets Google use messages to improve "
    "its AI. So maybe skip anything personal 🙂"
)


def render_privacy_notice():
    st.markdown(PRIVACY_NOTICE + ("" if GEMINI_PAID_TIER else FREE_TIER_NOTE))


def render_under_the_hood():
    if not is_admin():
        return
    with st.expander("🛠️ Under the hood"):
        st.toggle("Show grammar rules used", key="show_context")
        st.caption(f"Model: `{GEMINI_MODEL}` · anonymous metrics in {lakehouse.storage}")
        if lakehouse.last_azure_error:
            st.warning(f"Last Azure write failed: {lakehouse.last_azure_error}")
        df = lakehouse.get_gold_metrics()
        if df.empty:
            st.caption("No usage yet.")
        else:
            st.bar_chart(df, x="language", y="user_msgs", height=180)
            st.dataframe(df, hide_index=True)


def render_assistant(msg: dict, autoplay: bool = False):
    st.markdown(f"**{msg['content']}**")
    if msg.get("translation"):
        st.caption(f"{msg['translation_label']} · {msg['translation']}")
    if msg.get("correction"):
        st.info(msg["correction"], icon="✏️")
    if msg.get("audio"):
        st.audio(msg["audio"], format="audio/mp3", autoplay=autoplay)
    if st.session_state.get("show_context") and msg.get("context"):
        st.caption(f"📚 Grammar rules used: {msg['context']}")


# --- language picker (one language per session) -------------------------------
session = st.session_state.get("session")
if session and session["lang_key"] not in LANGUAGES:
    st.warning("That language was just removed from the app, so your session ended. Pick another one!")
    end_session()
    session = None

if session is None:
    st.markdown("##### Pick a language to start")
    st.caption("One language per session. You can switch any time by starting a new one.")
    columns = st.columns(len(LANGUAGES), gap="medium")
    for col, (key, cfg) in zip(columns, LANGUAGES.items()):
        with col, st.container(border=True, key=f"lang_card_{key}"):
            st.markdown(f'<div class="kz-native">{cfg.native_name or cfg.name}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="kz-tagline">{cfg.tagline or cfg.label}</div>', unsafe_allow_html=True)
            if st.button(f"Chat in {cfg.name} →", key=f"start_{key}", type="primary", width="stretch"):
                start_session(key)
                st.rerun()
    st.write("")
    with st.container(border=True):
        render_privacy_notice()
    with st.sidebar:
        render_under_the_hood()
    st.stop()


# --- chat ------------------------------------------------------------------------
lang = LANGUAGES[session["lang_key"]]
sync_language_rules(lang)  # no-op unless the rules file changed

with st.sidebar:
    st.markdown(f"### {lang.native_name or lang.name}")
    st.markdown(f'<span class="kz-chip">Session started {session["started"]}</span>', unsafe_allow_html=True)
    st.write("")
    reply_in_english = st.toggle(
        "💬 Reply in English",
        key="reply_in_english",
        help=f"On: I explain things in English. Off: I only speak {lang.name} with you.",
    )
    speak_replies = st.toggle("🔊 Read replies aloud", key="speak_replies", value=True)
    st.button("✨ New session", on_click=end_session, width="stretch")
    st.divider()
    with st.expander("🔒 Privacy"):
        render_privacy_notice()
    render_under_the_hood()

render_hero(f"Practising <b>{lang.name}</b>. Type, or tap the mic and just talk."
            if ENABLE_VOICE_INPUT else f"Practising <b>{lang.name}</b>. Type away!")

if lang.greeting:
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        st.markdown(f"**{lang.greeting}**")
        if lang.greeting_translation:
            st.caption(f"English · {lang.greeting_translation}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "assistant":
            render_assistant(msg)
        else:
            st.write(msg["content"])

prompt = st.chat_input(
    f"Say something in {lang.name}…",
    accept_audio=ENABLE_VOICE_INPUT,
)
if not prompt:
    st.stop()

# typed text and/or a voice recording
if isinstance(prompt, str):  # accept_audio=False gives a plain str
    user_text, recording = prompt.strip(), None
else:
    user_text, recording = (prompt.text or "").strip(), prompt.audio
if recording is not None:
    with st.spinner("🎙️ Listening…"):
        try:
            # force the session language (whisper mixes up marathi/hindi), auto-detect in english mode
            spoken = transcribe(recording, None if reply_in_english else lang.stt_lang)
            user_text = f"{user_text} {spoken}".strip()
        except Exception:
            st.error("Sorry, I couldn't make out that recording. Try again, or type it?")
if not user_text:
    st.stop()

limit_message = try_consume_reply()
if limit_message:
    st.warning(limit_message, icon="⏳")
    st.stop()

reply_mode = "english" if reply_in_english else "target"
input_type = "voice" if recording is not None else "text"

with st.chat_message("user", avatar=AVATARS["user"]):
    st.write(user_text)
st.session_state.messages.append({"role": "user", "content": user_text})
lakehouse.log_event(session["id"], "user", lang.name, reply_mode, input_type, chars=len(user_text))

history = [
    HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
    for m in st.session_state.messages
]
prompt_hint = lang.prompt_hint
if lang.greeting:
    prompt_hint += f'\nYou opened this conversation by saying: "{lang.greeting}"'

started = time.perf_counter()
with st.spinner("Thinking…"):
    try:
        result = get_graph().invoke({
            "messages": history,
            "language": lang.name,
            "language_key": lang.key,
            "prompt_hint": prompt_hint,
            "reply_in_english": reply_in_english,
            "context": "",
            "final_response": "",
            "translation": "",
            "correction": "",
        })
    except Exception as exc:
        log.warning("Agent failed: %s", type(exc).__name__)  # no content in logs
        st.session_state.messages.pop()  # keep turns alternating
        if "RESOURCE_EXHAUSTED" in str(exc) or "429" in str(exc):
            st.warning("Too many people chatting at once! Give it a minute and try again.", icon="⏳")
        else:
            st.error("Oops, something went wrong on my end. Try sending that again?")
        st.stop()

ai_text = str(result["final_response"])
latency_ms = int((time.perf_counter() - started) * 1000)

audio = None
if speak_replies and ai_text:
    try:
        audio = synthesize(ai_text, "en" if reply_in_english else lang.tts_lang)
    except Exception:
        st.caption("🔇 Couldn't read this one aloud.")

assistant_msg = {
    "role": "assistant",
    "content": ai_text,
    "translation": result["translation"],
    "translation_label": lang.name if reply_in_english else "English",
    "correction": result["correction"],
    "context": result["context"],
    "audio": audio,
}
with st.chat_message("assistant", avatar=AVATARS["assistant"]):
    render_assistant(assistant_msg, autoplay=True)

st.session_state.messages.append(assistant_msg)
lakehouse.log_event(
    session["id"], "assistant", lang.name, reply_mode, input_type, chars=len(ai_text), latency_ms=latency_ms
)
