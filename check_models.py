import os
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)
api_key = os.getenv("GEMINI_API_KEY")

print(".env loaded:", bool(api_key))
if not api_key:
    raise SystemExit("Fix: Copy .env.example to .env and set GEMINI_API_KEY=your_key")

client = genai.Client(api_key=api_key)
print("Available text-generation models:")
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []):
        print(" -", m.name)
