from datetime import datetime, timezone
from typing import Any
from pymongo import ASCENDING, DESCENDING, MongoClient

from memory_base import BaseMemoryStore, normalize_fact_key


class MongoMemoryManager(BaseMemoryStore):
    """Three-collection MongoDB memory engine solving context rot, stale memory,
    blind token spikes, and topic bleed.
    """

    def __init__(
        self,
        uri: str,
        db_name: str = "chatbot_db",
        session_id: str = "vipin_main",
        user_id: str = "vipin",
    ):
        if not uri:
            raise ValueError("MONGODB_URI is required.")

        self.session_id = session_id.strip()
        self.user_id = user_id.strip()
        self.client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        self.client.admin.command("ping")

        db = self.client[db_name]
        self.messages = db["messages"]
        self.sessions = db["sessions"]
        self.user_facts = db["user_facts"]

        self.messages.create_index([("session_id", ASCENDING), ("_id", ASCENDING)])
        self.user_facts.create_index(
            [("user_id", ASCENDING), ("key", ASCENDING), ("status", ASCENDING)]
        )
        self._ensure_session_exists(self.session_id)

    def _ensure_session_exists(self, session_id: str) -> None:
        now = datetime.now(timezone.utc)
        self.sessions.update_one(
            {"_id": session_id},
            {
                "$setOnInsert": {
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
            },
            upsert=True,
        )

    def add_message(self, role: str, text: str, token_count: int = 0) -> Any:
        if role not in ("user", "model"):
            raise ValueError("Role must be 'user' or 'model'.")

        clean_text = self.validate_input(text)
        now = datetime.now(timezone.utc)
        result = self.messages.insert_one(
            {
                "session_id": self.session_id,
                "role": role,
                "content": clean_text,
                "token_count": max(1, int(token_count or max(1, len(clean_text) // 4))),
                "created_at": now,
            }
        )
        self.sessions.update_one(
            {"_id": self.session_id},
            {"$set": {"updated_at": now}},
            upsert=True,
        )
        return result.inserted_id

    def _get_unsummarized_docs(self) -> list[dict[str, Any]]:
        state = self.get_session_state()
        query: dict[str, Any] = {"session_id": self.session_id}
        summarized_up_to = state.get("summarized_up_to_id")
        if summarized_up_to is not None:
            query["_id"] = {"$gt": summarized_up_to}
        return list(self.messages.find(query).sort("_id", ASCENDING))

    def get_context_window(self, max_tokens: int) -> tuple[list[dict], int]:
        docs = self._get_unsummarized_docs()
        if not docs:
            return [], 0

        selected: list[dict[str, Any]] = []
        used_tokens = 0
        for doc in reversed(docs):
            msg_tokens = int(doc.get("token_count") or max(1, len(doc["content"]) // 4))
            if selected and (used_tokens + msg_tokens > max_tokens):
                break
            selected.append(doc)
            used_tokens += msg_tokens

        selected.reverse()
        while len(selected) > 1 and selected[0]["role"] == "model":
            dropped = selected.pop(0)
            used_tokens -= int(dropped.get("token_count") or 0)

        history = [
            {"role": doc["role"], "parts": [{"text": doc["content"]}]}
            for doc in selected
        ]
        return history, max(0, used_tokens)

    def get_all_messages(self) -> list[dict[str, Any]]:
        return list(
            self.messages.find({"session_id": self.session_id}).sort("_id", ASCENDING)
        )

    def rollback_last_user_message(self) -> bool:
        latest = self.messages.find_one(
            {"session_id": self.session_id},
            projection={"_id": 1, "role": 1},
            sort=[("_id", DESCENDING)],
        )
        if latest and latest["role"] == "user":
            self.messages.delete_one({"_id": latest["_id"]})
            return True
        return False

    def count_total_messages(self) -> int:
        return self.messages.count_documents({"session_id": self.session_id})

    def get_session_state(self) -> dict[str, Any]:
        self._ensure_session_exists(self.session_id)
        return self.sessions.find_one({"_id": self.session_id})  # type: ignore[return-value]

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
        self.sessions.update_one(
            {"_id": self.session_id},
            {
                "$set": {
                    "rolling_summary": new_summary.strip(),
                    "summarized_up_to_id": summarized_up_to_id,
                    "updated_at": datetime.now(timezone.utc),
                },
                "$inc": {"summary_updates": 1},
            },
            upsert=True,
        )

    def record_usage(
        self, prompt_tokens: int, output_tokens: int, is_background: bool = False
    ) -> None:
        inc_fields: dict[str, int] = {
            "total_prompt_tokens": int(prompt_tokens),
            "total_output_tokens": int(output_tokens),
        }
        if is_background:
            inc_fields["background_tokens"] = int(prompt_tokens + output_tokens)
        else:
            inc_fields["total_turns"] = 1

        self.sessions.update_one(
            {"_id": self.session_id},
            {
                "$inc": inc_fields,
                "$set": {"updated_at": datetime.now(timezone.utc)},
            },
            upsert=True,
        )

    def add_pinned_rule(self, rule: str) -> list[str]:
        clean_rule = self.validate_input(rule)
        self.sessions.update_one(
            {"_id": self.session_id},
            {
                "$addToSet": {"pinned_rules": clean_rule},
                "$set": {"updated_at": datetime.now(timezone.utc)},
            },
            upsert=True,
        )
        return self.get_pinned_rules()

    def remove_pinned_rule(self, index_one_based: int) -> str:
        rules = self.get_pinned_rules()
        if index_one_based < 1 or index_one_based > len(rules):
            raise IndexError(f"Pin index must be between 1 and {len(rules)}.")
        removed = rules.pop(index_one_based - 1)
        self.sessions.update_one(
            {"_id": self.session_id},
            {
                "$set": {
                    "pinned_rules": rules,
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )
        return removed

    def get_pinned_rules(self) -> list[str]:
        state = self.get_session_state()
        return list(state.get("pinned_rules", []))

    def upsert_fact(self, key: str, value: str) -> dict[str, Any]:
        norm_key = normalize_fact_key(key)
        clean_val = self.validate_input(value)
        now = datetime.now(timezone.utc)

        existing = self.user_facts.find_one(
            {"user_id": self.user_id, "key": norm_key, "status": "active"}
        )

        if existing:
            if existing["value"].strip().lower() == clean_val.lower():
                return {"action": "unchanged", "key": norm_key, "value": clean_val}

            old_value = existing["value"]
            self.user_facts.update_one(
                {"_id": existing["_id"]},
                {"$set": {"status": "superseded", "superseded_at": now}},
            )
            self.user_facts.insert_one(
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

        self.user_facts.insert_one(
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
        query: dict[str, Any] = {"user_id": self.user_id}
        if not include_superseded:
            query["status"] = "active"
        return list(
            self.user_facts.find(query).sort([("status", ASCENDING), ("key", ASCENDING)])
        )

    def forget_fact(self, key: str) -> bool:
        norm_key = normalize_fact_key(key)
        now = datetime.now(timezone.utc)
        res = self.user_facts.update_many(
            {"user_id": self.user_id, "key": norm_key, "status": "active"},
            {"$set": {"status": "superseded", "superseded_at": now}},
        )
        return res.modified_count > 0

    def list_sessions(self) -> list[dict[str, Any]]:
        sessions = list(
            self.sessions.find({"user_id": self.user_id}).sort("updated_at", DESCENDING)
        )
        output = []
        for s in sessions:
            sid = s["_id"]
            output.append(
                {
                    "session_id": sid,
                    "is_current": sid == self.session_id,
                    "messages": self.messages.count_documents({"session_id": sid}),
                    "turns": s.get("total_turns", 0),
                    "has_summary": bool(s.get("rolling_summary")),
                    "pinned_count": len(s.get("pinned_rules", [])),
                }
            )
        return output

    def switch_session(self, new_session_id: str) -> None:
        clean_id = self.validate_input(new_session_id)
        self.session_id = clean_id
        self._ensure_session_exists(clean_id)

    def fork_session(self, new_session_id: str) -> int:
        target_id = self.validate_input(new_session_id)
        if target_id == self.session_id:
            raise ValueError("Fork name must be different from the current session.")
        if self.sessions.find_one({"_id": target_id}):
            raise ValueError(f"Session '{target_id}' already exists.")

        source_state = self.get_session_state()
        source_docs = self.get_all_messages()
        old_cursor = source_state.get("summarized_up_to_id")
        new_cursor = None

        for doc in source_docs:
            inserted = self.messages.insert_one(
                {
                    "session_id": target_id,
                    "role": doc["role"],
                    "content": doc["content"],
                    "token_count": doc.get("token_count", 1),
                    "created_at": doc.get("created_at", datetime.now(timezone.utc)),
                }
            )
            if old_cursor is not None and doc["_id"] == old_cursor:
                new_cursor = inserted.inserted_id

        now = datetime.now(timezone.utc)
        self.sessions.insert_one(
            {
                "_id": target_id,
                "user_id": self.user_id,
                "rolling_summary": source_state.get("rolling_summary", ""),
                "pinned_rules": list(source_state.get("pinned_rules", [])),
                "summarized_up_to_id": new_cursor,
                "summary_updates": source_state.get("summary_updates", 0),
                "total_turns": 0,
                "total_prompt_tokens": 0,
                "total_output_tokens": 0,
                "background_tokens": 0,
                "forked_from": self.session_id,
                "created_at": now,
                "updated_at": now,
            }
        )

        self.session_id = target_id
        return len(source_docs)

    def clear_session(self) -> None:
        self.messages.delete_many({"session_id": self.session_id})
        self.sessions.delete_one({"_id": self.session_id})
        self._ensure_session_exists(self.session_id)

    def close(self) -> None:
        self.client.close()
