"""Dev helper, not used by the app: list Gemini models available to the key in secret.env."""
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai  # google-genai, not the deprecated google.generativeai

load_dotenv(Path(__file__).resolve().parent / "secret.env")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("Models that support generateContent:")
try:
    for m in client.models.list():
        if "generateContent" in (m.supported_actions or []):
            print(f"- {m.name.removeprefix('models/')}")
except Exception as e:
    print(f"Error listing models: {e}")
