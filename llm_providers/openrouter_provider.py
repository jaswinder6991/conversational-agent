from __future__ import annotations

import json
import os

from typing import AsyncIterator

from openai import AsyncOpenAI
from pydantic import ValidationError

from engine.exceptions import LLMFailure
from engine.schema import FinalSynthesis, KnownSlot, SlotExtraction, SlotExtractions
from engine.state import ConversationState, Message
from engine.workflow import DEFAULT_LANGUAGE, SlotDefinition, WorkflowDefinition
from llm_providers.prompts import (
    build_extraction_system_prompt,
    build_final_system_prompt,
    build_reply_system_prompt,
    messages_to_openai,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4-flash"

# The SDK default is 600s with 2 silent retries. Survivable for text chat;
# catastrophic on the voice path, where this call sits inside a live session
# and a caller is listening to silence. Both are explicit so neither is an
# accident of the vendor's defaults.
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 1

_EXTRACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_slot_extractions",
        "description": "Report what the user's latest message told you about each slot.",
        "parameters": SlotExtractions.model_json_schema(),
    },
}

_FINAL_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_final_synthesis",
        "description": "Report the conversation summary and sentiment.",
        "parameters": FinalSynthesis.model_json_schema(),
    },
}


class OpenRouterLLMProvider:
    """LLMProvider backed by OpenRouter's OpenAI-compatible API. The model id
    is configuration (OPENROUTER_MODEL env var), not code — swapping models is
    a config change, not a code change (constitution: LLM provider abstraction).

    Every vendor/SDK exception is deliberately caught broadly and re-raised as
    LLMFailure: the engine must never see an openai.* exception type, a
    connection error, a rate-limit error, or anything else vendor-specific."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: AsyncOpenAI | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self._model = model or os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)
        self._client = client or AsyncOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY", ""),
            timeout=timeout if timeout is not None else DEFAULT_TIMEOUT_SECONDS,
            max_retries=max_retries if max_retries is not None else DEFAULT_MAX_RETRIES,
        )

    async def stream_reply(
        self,
        *,
        transcript: list[Message],
        open_slots: list[SlotDefinition],
        known_slots: list[KnownSlot],
        clarifications: dict[str, str] | None = None,
        pending_confirmation: dict[str, str] | None = None,
        workflow: WorkflowDefinition,
        language: str = DEFAULT_LANGUAGE,
    ) -> AsyncIterator[str]:
        """No tool_choice here on purpose. Forcing a tool call suppresses
        natural text, which is what made the old single-call design unable to
        say anything until the whole structured payload had been generated."""
        messages = messages_to_openai(
            transcript,
            build_reply_system_prompt(
                workflow,
                open_slots,
                known_slots,
                language=language,
                clarifications=clarifications,
                pending_confirmation=pending_confirmation,
            ),
        )
        try:
            stream = await self._client.chat.completions.create(
                model=self._model, messages=messages, stream=True
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except Exception as exc:
            raise LLMFailure(f"OpenRouter reply stream failed: {exc}") from exc

    async def extract_slots(
        self,
        *,
        transcript: list[Message],
        open_slots: list[SlotDefinition],
        known_slots: list[KnownSlot],
        clarifications: dict[str, str] | None = None,
        pending_confirmation: dict[str, str] | None = None,
        workflow: WorkflowDefinition,
        language: str = DEFAULT_LANGUAGE,
    ) -> SlotExtractions:
        """Still a forced tool call — left optional, smaller models skip it
        entirely. Off the critical path, so forcing it costs no perceived
        latency."""
        messages = messages_to_openai(
            transcript,
            build_extraction_system_prompt(
                workflow,
                open_slots,
                known_slots,
                language=language,
                clarifications=clarifications,
                pending_confirmation=pending_confirmation,
            ),
        )
        arguments = await self._call_tool(messages, _EXTRACTION_TOOL, "submit_slot_extractions")
        try:
            return SlotExtractions.model_validate(arguments)
        except ValidationError as exc:
            raise LLMFailure(f"malformed slot extractions from model: {exc}") from exc

    async def generate_final_synthesis(
        self,
        *,
        transcript: list[Message],
        state: ConversationState,
        workflow: WorkflowDefinition,
    ) -> FinalSynthesis:
        messages = messages_to_openai(transcript, build_final_system_prompt(workflow))
        arguments = await self._call_tool(messages, _FINAL_TOOL, "submit_final_synthesis")
        try:
            return FinalSynthesis.model_validate(arguments)
        except ValidationError as exc:
            raise LLMFailure(f"malformed final synthesis from model: {exc}") from exc

    async def _call_tool(self, messages: list[dict], tool: dict, tool_name: str) -> dict:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=[tool],
                tool_choice={"type": "function", "function": {"name": tool_name}},
            )
        except Exception as exc:
            raise LLMFailure(f"OpenRouter call failed: {exc}") from exc

        choice = response.choices[0] if response.choices else None
        tool_calls = getattr(choice.message, "tool_calls", None) if choice else None
        if not tool_calls:
            raise LLMFailure("OpenRouter response contained no tool call")

        try:
            return json.loads(tool_calls[0].function.arguments)
        except (json.JSONDecodeError, AttributeError, IndexError) as exc:
            raise LLMFailure(f"OpenRouter tool call arguments were not valid JSON: {exc}") from exc
