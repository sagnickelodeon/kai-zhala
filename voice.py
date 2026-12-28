"""STT via Groq Whisper, TTS via gTTS."""
import os
from io import BytesIO

import streamlit as st
from groq import Groq
from gtts import gTTS

from config import WHISPER_MODEL


class VoiceError(Exception):
    pass


@st.cache_resource
def get_groq_client() -> Groq | None:
    key = os.getenv("GROQ_API_KEY")
    return Groq(api_key=key) if key else None


def transcribe(audio_file, language: str | None) -> str:
    """language: iso-639-1 code, or None to auto-detect."""
    client = get_groq_client()
    if client is None:
        raise VoiceError("GROQ_API_KEY is not set in secret.env")
    kwargs = {"language": language} if language else {}
    result = client.audio.transcriptions.create(
        file=(getattr(audio_file, "name", None) or "speech.wav", audio_file.getvalue()),
        model=WHISPER_MODEL,
        **kwargs,
    )
    return result.text.strip()


def synthesize(text: str, lang_code: str) -> bytes:
    buf = BytesIO()
    gTTS(text=text, lang=lang_code).write_to_fp(buf)
    return buf.getvalue()
