import argparse
import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from context_engine import ContextEngine
from memory_base import BaseMemoryStore
from memory_ram import RAMMemoryManager

DEFAULT_MODEL = "gemini-4-helium"
DEFAULT_SESSION = "vipin_main"
DEFAULT_USER = "vipin"
MAX_WINDOW_TOKENS = 2000
KEEP_RECENT_TURNS = 2
SUMMARIZE_EVERY_TURNS = 2


def create_client() -> genai.Client:
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Copy .env.example to .env and paste your key."
        )
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=5,
                initial_delay=1.0,
                max_delay=16.0,
                exp_base=2.0,
                jitter=1.0,
                http_status_codes=[408, 429, 500, 502, 503, 504],
            ),
            timeout=60 * 1000,
        ),
    )


def create_memory_store(
    backend: str, session_id: str, user_id: str
) -> tuple[BaseMemoryStore, str]:
    if backend == "ram":
        return RAMMemoryManager(session_id=session_id, user_id=user_id), "RAM (In-Memory)"

    mongo_uri = os.getenv("MONGODB_URI")
    if not mongo_uri:
        raise RuntimeError(
            "MONGODB_URI not found in .env. Add MONGODB_URI or run with '--backend ram'."
        )
    from memory_mongo import MongoMemoryManager

    db_name = os.getenv("MONGODB_DB_NAME", "chatbot_db")
    store = MongoMemoryManager(
        uri=mongo_uri,
        db_name=db_name,
        session_id=session_id,
        user_id=user_id,
    )
    return store, f"MongoDB ({db_name})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Context-Aware AI Memory Engine CLI")
    parser.add_argument("--backend", choices=["mongo", "ram"], default=None)
    parser.add_argument("--session", default=DEFAULT_SESSION)
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    client = create_client()
    backend = (args.backend or os.getenv("STORAGE_BACKEND", "mongo")).strip().lower()
    model_name = args.model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    memory, backend_label = create_memory_store(backend, args.session, args.user)
    engine = ContextEngine(
        client=client,
        model_name=model_name,
        max_window_tokens=MAX_WINDOW_TOKENS,
        keep_recent_turns=KEEP_RECENT_TURNS,
        summarize_every_turns=SUMMARIZE_EVERY_TURNS,
    )

    print(f"CLI ready | Model: {model_name} | Backend: {backend_label} | Session: {memory.session_id}")
    print("Tip: For the React + Flask UI, run `python api.py` and `cd frontend && npm run dev`.\n")

    try:
        while True:
            user_input = input(f"[{memory.session_id}] You: ").strip()
            if user_input.lower() in ("exit", "quit"):
                break
            if user_input == "/history":
                w, wt = memory.get_context_window(engine.max_window_tokens)
                print(json.dumps(w, indent=2), f"\n(~{wt} tok)\n")
                continue
            try:
                res = engine.chat_turn(memory, user_input)
                print(f"\nBot: {res['reply']}\n")
            except Exception as err:
                print(f"[Error] {err}\n")
    finally:
        memory.close()


if __name__ == "__main__":
    main()
