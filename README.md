# Kai Zhala? (काय झालं?)

A small Streamlit app for practising **Marathi** or **German** by chatting with an AI tutor, by typing or by voice.

- Pick a language and just talk. The tutor replies in that language, with an English translation underneath.
- Marathi replies also come in English letters (*tumhi kay karta?*) if you can't read Devanagari yet. There's a toggle for it.
- Turn on **Reply in English** when you want explanations in English instead.
- Mistakes get a short correction, backed by a small set of grammar rules (`rag/*.txt`).
- Replies can be read aloud.
- One language per session. Start a new session to switch.

## Privacy

Chats aren't stored. They live only in your browser tab and disappear on refresh. Messages are sent to Google Gemini to generate replies, and voice recordings to Groq for transcription. The app only keeps anonymous usage counts (language, message length, response time).

## Running it

```bash
pip install -r requirements.txt
cp secret.env.example secret.env   # then fill in your keys and a password
streamlit run main.py
```

You'll need a Gemini API key and a Groq API key. See `secret.env.example` for all settings.

## Adding a language

Add an entry to `languages.json` and a rules file under `rag/`. No code changes needed. For a language not written in English letters, add `"romanize": true` to get the English-letters line.

## Built with

Streamlit, LangGraph, Gemini (chat and embeddings), ChromaDB, Groq Whisper, gTTS, DuckDB, and optionally Azure Blob Storage for usage metrics.
