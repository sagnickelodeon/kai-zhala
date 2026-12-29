"""Tutor graph: retrieve grammar rules -> generate a structured reply."""
import logging
import os
import time
from typing import TypedDict

import streamlit as st
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from config import GEMINI_MODEL, GEMINI_THINKING_LEVEL, MAX_HISTORY_MESSAGES
from rag import retrieve_rules
from romanize import to_latin

log = logging.getLogger(__name__)


class TutorReply(BaseModel):
    # named by language instead of reply/translation: flash-lite kept swapping those.
    # generate_node decides which one gets shown.
    target_text: str = Field(description="Your reply written in the language being learned (e.g. Marathi or German).")
    english_text: str = Field(description="The same reply written in English.")
    correction: str = Field(
        default="",
        description="Short English explanation of a mistake in the user's last message, or an empty string.",
    )
    romanized: str = Field(
        default="",
        description="target_text written in plain English letters (only when asked for), otherwise an empty string.",
    )


class AgentState(TypedDict):
    messages: list[BaseMessage]
    language: str           # english name
    language_key: str       # languages.json key, used as the rag filter
    prompt_hint: str
    reply_in_english: bool
    romanize: bool          # also write target_text in english letters
    context: str
    final_response: str
    translation: str
    correction: str
    romanized: str


@st.cache_resource
def get_llm(model: str, thinking_level: str) -> ChatGoogleGenerativeAI:
    kwargs = {"thinking_level": thinking_level} if model.startswith("gemini-3") and thinking_level else {}
    return ChatGoogleGenerativeAI(
        model=model,
        api_key=os.environ["GEMINI_API_KEY"],
        temperature=0.7,
        timeout=60,      # don't hang for minutes when the api is slow
        max_retries=1,
        **kwargs,
    )


def build_system_prompt(state: AgentState) -> str:
    lang = state["language"]
    if state["reply_in_english"]:
        mode = f"""
- ENGLISH MODE IS ON: the user wants explanations in English. Write your real reply in "english_text",
  in English. You are still teaching {lang}: quote useful {lang} words or phrases inside it.
- "target_text": the same reply in {lang}.
- Answer in English even if earlier replies in this conversation were in {lang}."""
    else:
        mode = f"""
- Write your real reply in "target_text", ONLY in {lang}, even if the user writes in English.
- "english_text": an English translation of that reply."""

    if state.get("romanize"):
        romanized = f"""
- "romanized": copy "target_text" word for word into plain English letters, the casual way people
  text {lang} (e.g. "tumhi kay karta?"). EVERY word in English letters, verbs too
  (आवडते -> avadte). No accents, no {lang} script, no translation. Same words, same order."""
    else:
        romanized = '\n- "romanized": always an empty string.'

    return f"""You are a friendly, patient {lang} tutor having a spoken conversation.
This session is fixed to {lang}. If the user asks to practise another language, politely
tell them to start a new session from the sidebar.

{state['prompt_hint']}

GRAMMAR CONTEXT (from the knowledge base; use it if relevant):
{state['context']}

INSTRUCTIONS:{mode}{romanized}
- Keep replies short (1-3 sentences): they may be read aloud.
- Ask a follow-up question to keep the conversation going.
- "correction": if the user's last message has a {lang} mistake, explain it briefly in English
  and give the corrected sentence. Otherwise use an empty string.
"""


def retrieve_node(state: AgentState):
    """Rules are optional context: retry once on embedding errors, then go without."""
    last_msg = str(state["messages"][-1].text)
    for attempt in range(2):
        try:
            rules = retrieve_rules(state["language_key"], last_msg)
            return {"context": "\n".join(rules) if rules else "No specific grammar rules found."}
        except Exception as exc:
            log.warning("Grammar retrieval failed (attempt %d): %s", attempt + 1, type(exc).__name__)
            time.sleep(0.5)
    return {"context": "No specific grammar rules found."}


def _latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 1.0


def _fix_swapped(target: str, english: str) -> tuple[str, str]:
    """For non-latin targets (marathi): if english_text is mostly non-latin, the model swapped them."""
    if _latin_share(english) < 0.5 and _latin_share(target) > _latin_share(english):
        return english, target
    return target, english


def _clean_romanized(romanized: str, target: str) -> str:
    """The model's romanization if it looks right, else our own transliteration."""
    # flash-lite sometimes leaves a word or two in devanagari ("mala puranpoli आवडते"):
    # convert just those and keep the rest of its line, it reads nicer than ours
    text = to_latin(romanized or "").strip()
    target_words, words = len(target.split()), len(text.split())
    looks_ok = (
        text and _latin_share(text) == 1.0  # no devanagari (or stray cyrillic) left in it
        and 0.5 * target_words <= words <= 2 * target_words + 1  # not a translation or a summary
    )
    if looks_ok:
        return text
    log.info("Model romanization missing or off, using fallback transliteration")
    return to_latin(target) if _latin_share(target) < 1.0 else ""


def generate_node(state: AgentState):
    llm = get_llm(GEMINI_MODEL, GEMINI_THINKING_LEVEL)
    messages = [SystemMessage(content=build_system_prompt(state))] + state["messages"][-MAX_HISTORY_MESSAGES:]

    reply = None
    try:
        reply = llm.with_structured_output(TutorReply).invoke(messages)
    except Exception as exc:  # output didn't match the schema
        # type only: parser errors include the model output
        log.warning("Structured output failed (%s); falling back to plain text", type(exc).__name__)

    if isinstance(reply, TutorReply):
        target, english = _fix_swapped(reply.target_text, reply.english_text)
        main, other = (english, target) if state["reply_in_english"] else (target, english)
        romanized = _clean_romanized(reply.romanized, target) if state.get("romanize") else ""
        return {"final_response": main, "translation": other, "correction": reply.correction, "romanized": romanized}

    raw = str(llm.invoke(messages).text)
    # plain-text fallback: only romanize if the reply actually is in the other script
    romanized = to_latin(raw) if state.get("romanize") and _latin_share(raw) < 0.5 else ""
    return {"final_response": raw, "translation": "", "correction": "", "romanized": romanized}


@st.cache_resource
def get_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("retriever", retrieve_node)
    workflow.add_node("generator", generate_node)
    workflow.add_edge(START, "retriever")
    workflow.add_edge("retriever", "generator")
    workflow.add_edge("generator", END)
    return workflow.compile()
