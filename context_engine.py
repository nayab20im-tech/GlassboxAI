import json
from typing import Any
from google import genai
from google.genai import types

from memory_base import BaseMemoryStore


BASE_SYSTEM_PROMPT = (
    "You are a concise, helpful AI engineering assistant. "
    "Respect all pinned rules strictly. Use the durable user facts, rolling summary, "
    "and recent messages to maintain continuity. If newer messages contradict older "
    "facts or summaries, always trust the newer information."
)

SUMMARIZER_PROMPT = (
    "You maintain a compact, accurate rolling memory summary for an ongoing conversation.\n"
    "Update the existing summary by integrating the newly archived messages.\n"
    "Rules:\n"
    "- Keep names, technical stack decisions, goals, constraints, and open tasks.\n"
    "- If a new message updates or contradicts an older detail, replace the old detail cleanly.\n"
    "- Drop small talk and filler.\n"
    "- Output 4 to 8 concise bullet points (under 200 words total)."
)

FACT_EXTRACTOR_PROMPT = (
    "Extract ONLY durable, explicit facts about the user or their active project from the "
    "latest user message (such as name, role, programming_language, database, framework, "
    "project_goal, preference, location). "
    "Do NOT extract questions, temporary chit-chat, or assumptions. "
    "Reuse an existing key if the user is updating a previously stored fact. "
    "If no durable facts are stated, return an empty list."
)

FACT_EXTRACTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "facts": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "key": {"type": "STRING"},
                    "value": {"type": "STRING"},
                },
                "required": ["key", "value"],
            },
        }
    },
    "required": ["facts"],
}


class ContextEngine:
    """Orchestrates token-budgeted context assembly, rolling summaries, and
    structured glass-box fact extraction on top of any BaseMemoryStore.
    """

    def __init__(
        self,
        client: genai.Client,
        model_name: str = "gemini-4-helium",
        max_window_tokens: int = 2000,
        keep_recent_turns: int = 2,
        summarize_every_turns: int = 2,
        enable_fact_extraction: bool = True,
    ):
        self.client = client
        self.model_name = model_name
        self.max_window_tokens = max_window_tokens
        self.keep_recent_messages = keep_recent_turns * 2
        self.summarize_batch_messages = summarize_every_turns * 2
        self.enable_fact_extraction = enable_fact_extraction

    def count_tokens_safe(self, text: str) -> int:
        # Local estimate avoids a separate Gemini network request per message.
        return max(1, (len(text) + 3) // 4)

    def build_system_instruction(self, memory: BaseMemoryStore) -> str:
        state = memory.get_session_state()
        pinned_rules = state.get("pinned_rules", [])
        active_facts = memory.get_facts(include_superseded=False)
        rolling_summary = state.get("rolling_summary", "")

        sections = [BASE_SYSTEM_PROMPT]

        if pinned_rules:
            rules_block = "\n".join(
                f"{idx}. {rule}" for idx, rule in enumerate(pinned_rules, start=1)
            )
            sections.append(f"=== PINNED RULES (ALWAYS FOLLOW) ===\n{rules_block}")

        if active_facts:
            facts_block = "\n".join(
                f"- {fact['key']}: {fact['value']}" for fact in active_facts
            )
            sections.append(f"=== VERIFIED USER FACTS ===\n{facts_block}")

        if rolling_summary:
            sections.append(
                f"=== CONVERSATION SUMMARY (OLDER TURNS) ===\n{rolling_summary}"
            )

        return "\n\n".join(sections)

    def extract_and_store_facts(
        self, memory: BaseMemoryStore, user_message: str
    ) -> list[dict[str, Any]]:
        if not self.enable_fact_extraction:
            return []

        existing_facts = memory.get_facts(include_superseded=False)
        existing_keys = [f"{f['key']}={f['value']}" for f in existing_facts]
        prompt = (
            f"EXISTING ACTIVE FACTS: {', '.join(existing_keys) if existing_keys else '(none)'}\n"
            f"LATEST USER MESSAGE: {user_message}"
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=FACT_EXTRACTOR_PROMPT,
                response_mime_type="application/json",
                response_schema=FACT_EXTRACTION_SCHEMA,
                temperature=0.0,
            ),
        )

        usage = response.usage_metadata
        if usage:
            memory.record_usage(
                usage.prompt_token_count or 0,
                usage.candidates_token_count or 0,
                is_background=True,
            )

        raw_json = (response.text or "").strip()
        if not raw_json:
            return []

        payload = json.loads(raw_json)
        changes: list[dict[str, Any]] = []
        for item in payload.get("facts", []):
            key = str(item.get("key", "")).strip()
            value = str(item.get("value", "")).strip()
            if not key or not value:
                continue
            outcome = memory.upsert_fact(key, value)
            if outcome["action"] in ("added", "updated"):
                changes.append(outcome)
        return changes

    def maybe_summarize(self, memory: BaseMemoryStore) -> bool:
        batch = memory.get_messages_to_summarize(
            keep_recent_messages=self.keep_recent_messages,
            min_batch_size=self.summarize_batch_messages,
        )
        if not batch:
            return False

        state = memory.get_session_state()
        existing_summary = state.get("rolling_summary", "")
        transcript_lines = [
            f"{doc['role'].upper()}: {doc['content']}" for doc in batch
        ]
        summarizer_input = (
            f"EXISTING SUMMARY:\n{existing_summary or '(None yet)'}\n\n"
            "NEW MESSAGES TO INTEGRATE:\n" + "\n".join(transcript_lines)
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=summarizer_input,
            config=types.GenerateContentConfig(
                system_instruction=SUMMARIZER_PROMPT,
                temperature=0.2,
            ),
        )

        new_summary = (response.text or "").strip()
        if not new_summary:
            return False

        usage = response.usage_metadata
        prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
        output_tokens = (usage.candidates_token_count or 0) if usage else 0

        memory.update_summary(new_summary, summarized_up_to_id=batch[-1]["_id"])
        memory.record_usage(prompt_tokens, output_tokens, is_background=True)
        return True

    def run_background_maintenance(
        self, memory: BaseMemoryStore, user_input: str
    ) -> dict[str, Any]:
        """Run non-critical memory work after the user has received a reply."""
        warnings: list[str] = []
        fact_changes: list[dict[str, Any]] = []
        try:
            fact_changes = self.extract_and_store_facts(memory, user_input)
        except Exception as err:
            warnings.append(f"Fact extraction skipped: {err}")

        summary_updated = False
        try:
            summary_updated = self.maybe_summarize(memory)
        except Exception as err:
            warnings.append(f"Rolling summary skipped: {err}")

        return {
            "fact_changes": fact_changes,
            "summary_updated": summary_updated,
            "warnings": warnings,
        }

    def chat_turn(
        self, memory: BaseMemoryStore, user_input: str, run_maintenance: bool = True
    ) -> dict[str, Any]:
        clean_input = memory.validate_input(user_input)
        user_tokens = self.count_tokens_safe(clean_input)

        memory.add_message("user", clean_input, token_count=user_tokens)

        try:
            system_prompt = self.build_system_instruction(memory)
            window, _ = memory.get_context_window(self.max_window_tokens)

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=window,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.4,
                    max_output_tokens=256,
                ),
            )

            reply_text = (response.text or "").strip()
            if not reply_text:
                raise RuntimeError("The model returned an empty response.")

            usage = response.usage_metadata
            prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
            output_tokens = (usage.candidates_token_count or 0) if usage else 0
            reply_tokens = (
                output_tokens
                if output_tokens > 0
                else self.count_tokens_safe(reply_text)
            )

            memory.add_message("model", reply_text, token_count=reply_tokens)
            memory.record_usage(prompt_tokens, output_tokens, is_background=False)
        except Exception:
            memory.rollback_last_user_message()
            raise

        maintenance = (
            self.run_background_maintenance(memory, clean_input)
            if run_maintenance
            else {"fact_changes": [], "summary_updated": False, "warnings": []}
        )

        updated_window, updated_window_tokens = memory.get_context_window(
            self.max_window_tokens
        )

        return {
            "reply": reply_text,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "window_messages": len(updated_window),
            "window_tokens": updated_window_tokens,
            "fact_changes": maintenance["fact_changes"],
            "summary_updated": maintenance["summary_updated"],
            "warnings": maintenance["warnings"],
        }
