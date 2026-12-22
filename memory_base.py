from abc import ABC, abstractmethod
import re
from typing import Any


def normalize_fact_key(key: str) -> str:
    """Normalizes a fact key to lowercase snake_case for clean deduplication."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")
    if not cleaned:
        raise ValueError("Fact key cannot be empty.")
    return cleaned


class BaseMemoryStore(ABC):
    """Repository contract implemented by both MongoDB and RAM memory backends."""

    session_id: str
    user_id: str

    def validate_input(self, text: str) -> str:
        """Validation gate: rejects non-string or blank/whitespace-only input."""
        if not isinstance(text, str):
            raise ValueError("Message must be a string.")
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Message cannot be empty.")
        return clean_text

    @abstractmethod
    def add_message(self, role: str, text: str, token_count: int = 0) -> Any:
        pass

    @abstractmethod
    def get_context_window(self, max_tokens: int) -> tuple[list[dict], int]:
        pass

    @abstractmethod
    def get_all_messages(self) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    def rollback_last_user_message(self) -> bool:
        pass

    @abstractmethod
    def count_total_messages(self) -> int:
        pass

    @abstractmethod
    def get_session_state(self) -> dict[str, Any]:
        pass

    @abstractmethod
    def get_messages_to_summarize(
        self, keep_recent_messages: int, min_batch_size: int
    ) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    def update_summary(self, new_summary: str, summarized_up_to_id: Any) -> None:
        pass

    @abstractmethod
    def record_usage(
        self, prompt_tokens: int, output_tokens: int, is_background: bool = False
    ) -> None:
        pass

    @abstractmethod
    def add_pinned_rule(self, rule: str) -> list[str]:
        pass

    @abstractmethod
    def remove_pinned_rule(self, index_one_based: int) -> str:
        pass

    @abstractmethod
    def get_pinned_rules(self) -> list[str]:
        pass

    @abstractmethod
    def upsert_fact(self, key: str, value: str) -> dict[str, Any]:
        pass

    @abstractmethod
    def get_facts(self, include_superseded: bool = False) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    def forget_fact(self, key: str) -> bool:
        pass

    @abstractmethod
    def list_sessions(self) -> list[dict[str, Any]]:
        pass

    @abstractmethod
    def switch_session(self, new_session_id: str) -> None:
        pass

    @abstractmethod
    def fork_session(self, new_session_id: str) -> int:
        pass

    @abstractmethod
    def clear_session(self) -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass
