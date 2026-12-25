"""Flask REST API for the Context-Aware AI Memory Engine (React + Flask).

Run in development:
    python api.py

Serves JSON endpoints under /api/* and optionally serves the production React
bundle from frontend/dist/ if you run `npm run build` inside frontend/.
"""

import atexit
from datetime import datetime
import os
import threading
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from google import genai
from google.genai import types

from context_engine import ContextEngine
from memory_base import BaseMemoryStore
from memory_ram import RAMMemoryManager

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_SESSION = "vipin_main"
DEFAULT_USER = "vipin"
MAX_WINDOW_TOKENS = 2000
KEEP_RECENT_TURNS = 2
SUMMARIZE_EVERY_TURNS = 2

load_dotenv(override=True)

FRONTEND_DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "dist")
app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")
CORS(app, resources={r"/api/*": {"origins": "*"}})

_lock = threading.Lock()


def _create_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not found in .env. Copy .env.example to .env and paste your key."
        )
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=0.5,
                max_delay=2.0,
                exp_base=2.0,
                jitter=1.0,
                http_status_codes=[408, 429, 500, 502, 503, 504],
            ),
            timeout=35 * 1000,
        ),
    )


def _create_memory_store() -> tuple[BaseMemoryStore, str]:
    backend = os.getenv("STORAGE_BACKEND", "mongo").strip().lower()
    if backend == "ram":
        return RAMMemoryManager(session_id=DEFAULT_SESSION, user_id=DEFAULT_USER), "RAM (In-Memory)"

    mongo_uri = os.getenv("MONGODB_URI")
    if not mongo_uri:
        raise RuntimeError(
            "MONGODB_URI not found in .env. Add MONGODB_URI or set STORAGE_BACKEND=ram."
        )
    from memory_mongo import MongoMemoryManager

    db_name = os.getenv("MONGODB_DB_NAME", "chatbot_db")
    store = MongoMemoryManager(
        uri=mongo_uri,
        db_name=db_name,
        session_id=DEFAULT_SESSION,
        user_id=DEFAULT_USER,
    )
    return store, f"MongoDB ({db_name})"


_client = _create_genai_client()
_memory, _backend_label = _create_memory_store()
_model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
_engine = ContextEngine(
    client=_client,
    model_name=_model_name,
    max_window_tokens=MAX_WINDOW_TOKENS,
    keep_recent_turns=KEEP_RECENT_TURNS,
    summarize_every_turns=SUMMARIZE_EVERY_TURNS,
)

atexit.register(_memory.close)


def _to_iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value) if value is not None else None


def _select_session(session_id: str | None) -> None:
    if session_id and session_id.strip() and session_id.strip() != _memory.session_id:
        _memory.switch_session(session_id.strip())


def _serialize_state() -> dict[str, Any]:
    state = _memory.get_session_state()
    cursor = state.get("summarized_up_to_id")
    raw_window, window_tokens = _memory.get_context_window(_engine.max_window_tokens)
    all_docs = _memory.get_all_messages()

    messages_payload = []
    for doc in all_docs:
        is_compressed = cursor is not None and doc["_id"] <= cursor
        messages_payload.append(
            {
                "id": str(doc["_id"]),
                "role": doc["role"],
                "content": doc["content"],
                "token_count": int(doc.get("token_count", 0)),
                "compressed": bool(is_compressed),
                "created_at": _to_iso(doc.get("created_at")),
            }
        )

    facts_all = [
        {
            "key": f["key"],
            "value": f["value"],
            "status": f["status"],
            "source_session": f.get("source_session"),
            "updated_at": _to_iso(f.get("updated_at")),
        }
        for f in _memory.get_facts(include_superseded=True)
    ]

    return {
        "session_id": _memory.session_id,
        "user_id": _memory.user_id,
        "backend": _backend_label,
        "model": _engine.model_name,
        "messages": messages_payload,
        "raw_window": raw_window,
        "window_tokens": window_tokens,
        "max_window_tokens": _engine.max_window_tokens,
        "rolling_summary": state.get("rolling_summary", ""),
        "pinned_rules": list(state.get("pinned_rules", [])),
        "facts": facts_all,
        "sessions": _memory.list_sessions(),
        "system_prompt": _engine.build_system_instruction(_memory),
        "stats": {
            "total_turns": int(state.get("total_turns", 0)),
            "archived_messages": _memory.count_total_messages(),
            "active_window_messages": len(raw_window),
            "summary_updates": int(state.get("summary_updates", 0)),
            "total_prompt_tokens": int(state.get("total_prompt_tokens", 0)),
            "total_output_tokens": int(state.get("total_output_tokens", 0)),
            "background_tokens": int(state.get("background_tokens", 0)),
            "grand_total_tokens": int(state.get("total_prompt_tokens", 0))
            + int(state.get("total_output_tokens", 0)),
        },
    }


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "backend": _backend_label, "model": _engine.model_name})


@app.get("/api/state")
def get_state():
    session_id = request.args.get("session_id")
    with _lock:
        _select_session(session_id)
        return jsonify(_serialize_state())


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    message = body.get("message", "")
    session_id = body.get("session_id")

    with _lock:
        try:
            _select_session(session_id)
            task_session = _memory.session_id
            result = _engine.chat_turn(_memory, message, run_maintenance=False)
            response_state = _serialize_state()

            # Fact extraction and summarization are useful but should not delay
            # the visible assistant reply. Run them after this request releases
            # the lock, then restore whichever session is currently selected.
            def maintain_memory() -> None:
                with _lock:
                    active_session = _memory.session_id
                    try:
                        _select_session(task_session)
                        _engine.run_background_maintenance(_memory, message)
                    except Exception as background_err:
                        app.logger.warning("Background memory maintenance failed: %s", background_err)
                    finally:
                        _select_session(active_session)

            threading.Thread(target=maintain_memory, daemon=True).start()

            return jsonify(
                {
                    "reply": result["reply"],
                    "prompt_tokens": result["prompt_tokens"],
                    "output_tokens": result["output_tokens"],
                    "fact_changes": [],
                    "summary_updated": False,
                    "memory_processing": "background",
                    "warnings": [],
                    "state": response_state,
                }
            )
        except ValueError as err:
            return jsonify({"error": str(err)}), 400
        except Exception as err:
            return jsonify({"error": f"API Error (user turn rolled back): {err}"}), 502


@app.post("/api/sessions/switch")
def switch_session():
    body = request.get_json(silent=True) or {}
    session_id = str(body.get("session_id", "")).strip()
    if not session_id:
        return jsonify({"error": "session_id is required."}), 400

    with _lock:
        try:
            _memory.switch_session(session_id)
            return jsonify(_serialize_state())
        except ValueError as err:
            return jsonify({"error": str(err)}), 400


@app.post("/api/sessions/fork")
def fork_session():
    body = request.get_json(silent=True) or {}
    source_id = body.get("source_session_id")
    new_id = str(body.get("new_session_id", "")).strip()
    if not new_id:
        return jsonify({"error": "new_session_id is required."}), 400

    with _lock:
        try:
            _select_session(source_id)
            copied = _memory.fork_session(new_id)
            return jsonify({"copied_messages": copied, "state": _serialize_state()})
        except ValueError as err:
            return jsonify({"error": str(err)}), 400


@app.post("/api/sessions/clear")
def clear_session():
    body = request.get_json(silent=True) or {}
    session_id = body.get("session_id")
    with _lock:
        _select_session(session_id)
        _memory.clear_session()
        return jsonify(_serialize_state())


@app.post("/api/pins")
def add_pin():
    body = request.get_json(silent=True) or {}
    rule = str(body.get("rule", "")).strip()
    session_id = body.get("session_id")
    if not rule:
        return jsonify({"error": "rule is required."}), 400

    with _lock:
        try:
            _select_session(session_id)
            _memory.add_pinned_rule(rule)
            return jsonify(_serialize_state())
        except ValueError as err:
            return jsonify({"error": str(err)}), 400


@app.delete("/api/pins/<int:index>")
def remove_pin(index: int):
    session_id = request.args.get("session_id")
    with _lock:
        try:
            _select_session(session_id)
            _memory.remove_pinned_rule(index)
            return jsonify(_serialize_state())
        except IndexError as err:
            return jsonify({"error": str(err)}), 400


@app.post("/api/facts")
def upsert_fact():
    body = request.get_json(silent=True) or {}
    key = str(body.get("key", "")).strip()
    value = str(body.get("value", "")).strip()
    session_id = body.get("session_id")
    if not key or not value:
        return jsonify({"error": "Both key and value are required."}), 400

    with _lock:
        try:
            _select_session(session_id)
            outcome = _memory.upsert_fact(key, value)
            return jsonify({"outcome": outcome, "state": _serialize_state()})
        except ValueError as err:
            return jsonify({"error": str(err)}), 400


@app.delete("/api/facts/<path:key>")
def forget_fact(key: str):
    session_id = request.args.get("session_id")
    with _lock:
        try:
            _select_session(session_id)
            _memory.forget_fact(key)
            return jsonify(_serialize_state())
        except ValueError as err:
            return jsonify({"error": str(err)}), 400


# Serve production React build if frontend/dist exists
@app.get("/")
def serve_react_index():
    index_path = os.path.join(FRONTEND_DIST, "index.html")
    if os.path.exists(index_path):
        return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify(
        {
            "message": "Flask API is running. Start the React UI with `cd frontend && npm run dev`.",
            "health": "/api/health",
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5000"))
    print(f"Flask API running at http://127.0.0.1:{port} | Backend: {_backend_label} | Model: {_engine.model_name}")
    app.run(host="127.0.0.1", port=port, debug=True, use_reloader=False)
