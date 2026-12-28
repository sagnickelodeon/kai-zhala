"""Grammar rules index: Chroma + Gemini embeddings."""
import hashlib
import os
import re

import streamlit as st
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import BASE_DIR, GEMINI_EMBEDDING_MODEL, LanguageConfig

# one collection per embedding model, vectors from different models don't mix
COLLECTION_NAME = "grammar_rules_" + re.sub(r"[^a-zA-Z0-9_-]", "_", GEMINI_EMBEDDING_MODEL)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> Chroma:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        api_key=os.environ["GEMINI_API_KEY"],
        output_dimensionality=768,  # default 3072 is overkill for ~50 rules
    )
    return Chroma(
        persist_directory=str(BASE_DIR / "chroma_db"),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


@st.cache_resource(show_spinner="Indexing grammar rules…")
def _sync(lang_key: str, rules: tuple[str, ...], digest: str) -> int:
    db = get_vector_store()
    existing = db.get(where={"language": lang_key}, include=["metadatas"])
    ids = existing["ids"]
    if ids and all(m.get("rules_hash") == digest for m in existing["metadatas"]):
        return len(ids)  # up to date
    if ids:
        db.delete(ids=ids)
    if rules:
        db.add_texts(
            list(rules),
            metadatas=[{"language": lang_key, "topic": "grammar", "rules_hash": digest}] * len(rules),
            ids=[f"{lang_key}-{i}" for i in range(len(rules))],
        )
    return len(rules)


def sync_language_rules(lang: LanguageConfig) -> int:
    """Re-index a language if its rules file changed. Cached on the file hash."""
    rules = tuple(lang.load_rules())
    digest = hashlib.sha256("\n".join(rules).encode("utf-8")).hexdigest()[:16]
    return _sync(lang.key, rules, digest)


def retrieve_rules(lang_key: str, query: str, k: int = 2) -> list[str]:
    docs = get_vector_store().similarity_search(query, k=k, filter={"language": lang_key})
    return [d.page_content for d in docs]
