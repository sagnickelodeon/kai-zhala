"""Settings from env + the language list in languages.json."""
import json
import logging
import os
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

BASE_DIR = Path(__file__).resolve().parent
LANGUAGES_FILE = BASE_DIR / "languages.json"

load_dotenv(dotenv_path=BASE_DIR / "secret.env")

# everything here can be overridden in secret.env / streamlit secrets
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# gemini 3 only: minimal | low | medium | high. thinking tokens are billed as output,
# low was ~4x faster and cheaper than the default in testing
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3")
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
ENABLE_VOICE_INPUT = os.getenv("ENABLE_VOICE_INPUT", "1") != "0"
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# set to 1 once billing is on. only changes the privacy notice (free tier lets google train on prompts)
GEMINI_PAID_TIER = os.getenv("GEMINI_PAID_TIER", "0") == "1"

# everything shown in the app (and the daily limit) uses this. timestamps are stored in utc
try:
    APP_TIMEZONE = ZoneInfo(os.getenv("APP_TIMEZONE", "Asia/Kolkata"))
except (ZoneInfoNotFoundError, ValueError):
    logging.getLogger(__name__).warning("Unknown APP_TIMEZONE, using Asia/Kolkata")
    APP_TIMEZONE = ZoneInfo("Asia/Kolkata")


def now_local() -> datetime:
    return datetime.now(APP_TIMEZONE)


def today_local() -> date:
    return now_local().date()


# optional. without it metrics go to a local duckdb file, which streamlit cloud wipes on reboot
AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")
AZURE_CONTAINER = os.getenv("AZURE_CONTAINER", "kai-zhala-container")

# no APP_PASSWORD = app stays locked. ALLOW_NO_PASSWORD=1 is for local dev only
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
ALLOW_NO_PASSWORD = os.getenv("ALLOW_NO_PASSWORD", "0") == "1"
# admin login also gets the stats/debug panel. ignored if empty or same as APP_PASSWORD
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

# caps on tutor replies, keeps the api bill bounded if the link leaks
DAILY_MESSAGE_LIMIT = int(os.getenv("DAILY_MESSAGE_LIMIT", "300"))      # all users, per day
SESSION_MESSAGE_LIMIT = int(os.getenv("SESSION_MESSAGE_LIMIT", "60"))


class ConfigError(Exception):
    pass


class LanguageConfig(BaseModel):
    key: str
    label: str          # "Deutsch (German)"
    name: str           # english name, used in prompts
    stt_lang: str       # whisper code (iso-639-1)
    tts_lang: str       # gtts code
    prompt_hint: str = ""
    rules_file: str     # relative to src/
    # ui only
    native_name: str = ""
    greeting: str = ""              # shown at the start of a session
    greeting_translation: str = ""
    tagline: str = ""
    # non-latin scripts: also show replies in english letters ("tumhi kay karta?")
    romanize: bool = False
    greeting_romanized: str = ""

    @property
    def rules_path(self) -> Path:
        return BASE_DIR / self.rules_file

    def load_rules(self) -> list[str]:
        if not self.rules_path.exists():
            return []
        lines = self.rules_path.read_text(encoding="utf-8").splitlines()
        return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


@st.cache_data(show_spinner=False)
def _load_languages(_mtime: float) -> dict[str, LanguageConfig]:
    try:
        raw = json.loads(LANGUAGES_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"{LANGUAGES_FILE.name} not found next to main.py")
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{LANGUAGES_FILE.name} is not valid JSON: {exc}")

    if not isinstance(raw, dict) or not raw:
        raise ConfigError(f"{LANGUAGES_FILE.name} must be a non-empty object of languages")

    languages = {}
    for key, entry in raw.items():
        try:
            languages[key] = LanguageConfig(key=key, **entry)
        except (ValidationError, TypeError) as exc:
            raise ConfigError(f"Language '{key}' in {LANGUAGES_FILE.name} is invalid:\n{exc}")
    return languages


def load_languages() -> dict[str, LanguageConfig]:
    """Cached; mtime in the cache key so edits to languages.json are picked up."""
    mtime = LANGUAGES_FILE.stat().st_mtime if LANGUAGES_FILE.exists() else 0.0
    return _load_languages(mtime)
