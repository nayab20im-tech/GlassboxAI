from datetime import datetime, timezone
from typing import Any

from memory_base import BaseMemoryStore, normalize_fact_key


class RAMMemoryManager(BaseMemoryStore):
    """In-memory implementation of BaseMemoryStore for offline tests or RAM fallback."""

    def __init__(self, session_id: str = "vipin_main", user_id: str = "vipin"):
        self.session_id = session_id.strip()
        self.user_id = user_id.strip()
        self._next_id = 1
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._facts: list[dict[str, Any]] = []
        self._ensure_session_exists(self.session_id)

    def _ensure_session_exists(self, session_id: str) -> None:
        if session_id not in self._sessions:
            now = datetime.now(timezone.utc)
            self._sessions[session_id] = {
                "_id": session_id,
                "user_id": self.user_id,
                "rolling_summary": "",
                "pinned_rules": [],
                "summarized_up_to_id": None,
                "summary_updates": 0,
                "total_turns": 0,
                "total_prompt_tokens": 0,
                "total_output_tokens": 0,
                "background_tokens": 0,
                "created_at": now,
                "updated_at": now,
            }
            self._messages[session_id] = []

    def add_message(self, role: str, text: str, token_count: int = 0) -> int:
        if role not in ("user", "model"):
            raise ValueError("Role must be 'user' or 'model'.")
        clean_text = self.validate_input(text)
        msg_id = self._next_id
        self._next_id += 1
        now = datetime.now(timezone.utc)
        self._messages[self.session_id].append(
            {
                "_id": msg_id,
                "session_id": self.session_id,
                "role": role,
                "content": clean_text,
                "token_count": max(1, int(token_count or max(1, len(clean_text) // 4))),
                "created_at": now,
            }
        )
        self._sessions[self.session_id]["updated_at"] = now
        return msg_id

    def _get_unsummarized_docs(self) -> list[dict[str, Any]]:
        cursor = self._sessions[self.session_id].get("summarized_up_to_id")
        docs = self._messages[self.session_id]
        if cursor is None:
            return list(docs)
        return [d for d in docs if d["_id"] > cursor]

    def get_context_window(self, max_tokens: int) -> tuple[list[dict], int]:
        docs = self._get_unsummarized_docs()
        if not docs:
            return [], 0

        selected: list[dict[str, Any]] = []
        used_tokens = 0
        for doc in reversed(docs):
            msg_tokens = int(doc["token_count"])
            if selected and (used_tokens + msg_tokens > max_tokens):
                break
            selected.append(doc)
            used_tokens += msg_tokens

        selected.reverse()
        while len(selected) > 1 and selected[0]["role"] == "model":
            dropped = selected.pop(0)
            used_tokens -= int(dropped["token_count"])

        history = [
            {"role": doc["role"], "parts": [{"text": doc["content"]}]}
            for doc in selected
        ]
        return history, max(0, used_tokens)

    def get_all_messages(self) -> list[dict[str, Any]]:
        return list(self._messages[self.session_id])

    def rollback_last_user_message(self) -> bool:
        msgs = self._messages[self.session_id]
        if msgs and msgs[-1]["role"] == "user":
            msgs.pop()
            return True
        return False

    def count_total_messages(self) -> int:
        return len(self._messages[self.session_id])

    def get_session_state(self) -> dict[str, Any]:
        self._ensure_session_exists(self.session_id)
        return dict(self._sessions[self.session_id])

    def get_messages_to_summarize(
        self, keep_recent_messages: int, min_batch_size: int
    ) -> list[dict[str, Any]]:
        docs = self._get_unsummarized_docs()
        if len(docs) < keep_recent_messages + min_batch_size:
            return []
        candidates = docs[:-keep_recent_messages]
        while candidates and candidates[-1]["role"] != "model":
            candidates.pop()
        if len(candidates) < min_batch_size:
            return []
        return candidates

    def update_summary(self, new_summary: str, summarized_up_to_id: Any) -> None:
        state = self._sessions[self.session_id]
        state["rolling_summary"] = new_summary.strip()
        state["summarized_up_to_id"] = summarized_up_to_id
        state["summary_updates"] += 1
        state["updated_at"] = datetime.now(timezone.utc)

    def record_usage(
        self, prompt_tokens: int, output_tokens: int, is_background: bool = False
    ) -> None:
        state = self._sessions[self.session_id]
        state["total_prompt_tokens"] += int(prompt_tokens)
        state["total_output_tokens"] += int(output_tokens)
        if is_background:
            state["background_tokens"] += int(prompt_tokens + output_tokens)
        else:
            state["total_turns"] += 1
        state["updated_at"] = datetime.now(timezone.utc)

    def add_pinned_rule(self, rule: str) -> list[str]:
        clean_rule = self.validate_input(rule)
        rules = self._sessions[self.session_id]["pinned_rules"]
        if clean_rule not in rules:
            rules.append(clean_rule)
        return list(rules)

    def remove_pinned_rule(self, index_one_based: int) -> str:
        rules = self._sessions[self.session_id]["pinned_rules"]
        if index_one_based < 1 or index_one_based > len(rules):
            raise IndexError(f"Pin index must be between 1 and {len(rules)}.")
        return rules.pop(index_one_based - 1)

    def get_pinned_rules(self) -> list[str]:
        return list(self._sessions[self.session_id]["pinned_rules"])

    def upsert_fact(self, key: str, value: str) -> dict[str, Any]:
        norm_key = normalize_fact_key(key)
        clean_val = self.validate_input(value)
        now = datetime.now(timezone.utc)

        for fact in self._facts:
            if (
                fact["user_id"] == self.user_id
                and fact["key"] == norm_key
                and fact["status"] == "active"
            ):
                if fact["value"].strip().lower() == clean_val.lower():
                    return {"action": "unchanged", "key": norm_key, "value": clean_val}
                old_value = fact["value"]
                fact["status"] = "superseded"
                fact["superseded_at"] = now
                self._facts.append(
                    {
                        "user_id": self.user_id,
                        "key": norm_key,
                        "value": clean_val,
                        "status": "active",
                        "source_session": self.session_id,
                        "created_at": now,
                        "updated_at": now,
                    }
                )
                return {
                    "action": "updated",
                    "key": norm_key,
                    "value": clean_val,
                    "previous_value": old_value,
                }

        self._facts.append(
            {
                "user_id": self.user_id,
                "key": norm_key,
                "value": clean_val,
                "status": "active",
                "source_session": self.session_id,
                "created_at": now,
                "updated_at": now,
            }
        )
        return {"action": "added", "key": norm_key, "value": clean_val}

    def get_facts(self, include_superseded: bool = False) -> list[dict[str, Any]]:
        result = [f for f in self._facts if f["user_id"] == self.user_id]
        if not include_superseded:
            result = [f for f in result if f["status"] == "active"]
        return sorted(result, key=lambda x: (x["status"], x["key"]))

    def forget_fact(self, key: str) -> bool:
        norm_key = normalize_fact_key(key)
        changed = False
        now = datetime.now(timezone.utc)
        for fact in self._facts:
            if (
                fact["user_id"] == self.user_id
                and fact["key"] == norm_key
                and fact["status"] == "active"
            ):
                fact["status"] = "superseded"
                fact["superseded_at"] = now
                changed = True
        return changed

    def list_sessions(self) -> list[dict[str, Any]]:
        ordered = sorted(
            self._sessions.values(), key=lambda s: s["updated_at"], reverse=True
        )
        return [
            {
                "session_id": s["_id"],
                "is_current": s["_id"] == self.session_id,
                "messages": len(self._messages[s["_id"]]),
                "turns": s["total_turns"],
                "has_summary": bool(s["rolling_summary"]),
                "pinned_count": len(s["pinned_rules"]),
            }
            for s in ordered
        ]

    def switch_session(self, new_session_id: str) -> None:
        clean_id = self.validate_input(new_session_id)
        self.session_id = clean_id
        self._ensure_session_exists(clean_id)

    def fork_session(self, new_session_id: str) -> int:
        target_id = self.validate_input(new_session_id)
        if target_id == self.session_id:
            raise ValueError("Fork name must be different from the current session.")
        if target_id in self._sessions:
            raise ValueError(f"Session '{target_id}' already exists.")

        source_state = self._sessions[self.session_id]
        source_docs = self._messages[self.session_id]
        old_cursor = source_state.get("summarized_up_to_id")
        new_cursor = None
        cloned_docs = []

        for doc in source_docs:
            new_id = self._next_id
            self._next_id += 1
            cloned_docs.append({**doc, "_id": new_id, "session_id": target_id})
            if old_cursor is not None and doc["_id"] == old_cursor:
                new_cursor = new_id

        now = datetime.now(timezone.utc)
        self._messages[target_id] = cloned_docs
        self._sessions[target_id] = {
            "_id": target_id,
            "user_id": self.user_id,
            "rolling_summary": source_state["rolling_summary"],
            "pinned_rules": list(source_state["pinned_rules"]),
            "summarized_up_to_id": new_cursor,
            "summary_updates": source_state["summary_updates"],
            "total_turns": 0,
            "total_prompt_tokens": 0,
            "total_output_tokens": 0,
            "background_tokens": 0,
            "forked_from": self.session_id,
            "created_at": now,
            "updated_at": now,
        }
        self.session_id = target_id
        return len(cloned_docs)

    def clear_session(self) -> None:
        self._messages.pop(self.session_id, None)
        self._sessions.pop(self.session_id, None)
        self._ensure_session_exists(self.session_id)

    def close(self) -> None:
        pass
