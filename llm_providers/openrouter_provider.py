from __future__ import annotations

import json
import os

from typing import AsyncIterator

from openai import AsyncOpenAI
from pydantic import ValidationError

from engine.exceptions import LLMFailure
from engine.knowledge import Passage
from engine.schema import FinalSynthesis, KnownSlot, SlotExtraction, SlotExtractions
from engine.state import ConversationState, Message
from engine.workflow import DEFAULT_LANGUAGE, SlotDefinition, WorkflowDefinition
from llm_providers.prompts import (
    build_extraction_system_prompt,
    build_final_system_prompt,
    build_reply_system_prompt,
    messages_to_openai,
)

# Overridable so a load test can point the whole provider at a local mock that
# speaks the same wire protocol — same SDK, same connection pool, same stream
# parsing, same forced-tool-call path, only the host changes. Nothing in the
# app should ever set this in normal operation.
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
# Kept in sync with config/settings.py, which is where the real defaults live —
# everything in the app reaches this class through llm_providers.factory.
DEFAULT_MODEL = "anthropic/claude-haiku-4.5"

# The SDK default is 600s with 2 silent retries. Survivable for text chat;
# catastrophic on the voice path, where this call sits inside a live session
# and a caller is listening to silence. Both are explicit so neither is an
# accident of the vendor's defaults.
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 1

# OpenRouter serves a given model from several providers and by default balances
# on price. For the reply that is the wrong axis: measured over interleaved runs
# against the same prompt, default routing reached the first token in 1.22s
# median with a long tail (2.06s worst), while latency-sorted routing reached it
# in 0.57s with almost no spread (0.48-0.71s). On a voice call the tail is what
# gets noticed — a caller hears an inconsistent pause, not an average.
#
# Deliberately scoped to `stream_reply`. Extraction forces a tool call, and
# support for that varies between providers; routing it by latency could land on
# one that ignores the forcing and turn a correctness-critical call into a silent
# failure. The reply is plain text with no tool surface, so it is the safe half.
REPLY_ROUTING = {"provider": {"sort": "latency"}}

_EXTRACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_slot_extractions",
        "description": "Report what the user's latest message told you about each slot.",
        "parameters": SlotExtractions.model_json_schema(),
    },
}

_FINAL_INSTRUCTION = "The conversation has ended. Summarise it now."
"""Appended so the synthesis call does not end on an assistant message.

Unlike extraction — which runs while the agent's reply is still streaming and
therefore always ends on the user — this one runs after the closing line has
been said, so the transcript's last turn is the agent's. Anthropic reads a
trailing assistant message as a prefill to continue, and the Claude 5 models
reject it outright ("does not support assistant message prefill") on every
provider OpenRouter routes to. Haiku accepts it, which is why this surfaced only
when extraction moved to a stronger model: the failure is survivable
(`FinalizationEngine` degrades to an empty summary) and so it was silent."""

_FINAL_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_final_synthesis",
        "description": "Report the conversation summary and sentiment.",
        "parameters": FinalSynthesis.model_json_schema(),
    },
}


class OpenRouterLLMProvider:
    """LLMProvider backed by OpenRouter's OpenAI-compatible API. Model ids are
    configuration, not code — and there are two of them, because the two calls
    in a turn have different requirements. The streamed reply is on the
    latency-critical path (a caller is waiting to hear something) and is
    low-stakes; extraction is off the critical path and is where a mistake
    corrupts the record. So the reply can run on a fast cheap model while
    extraction (and the once-per-conversation final synthesis) runs on a
    stronger one.

    Every vendor/SDK exception is deliberately caught broadly and re-raised as
    LLMFailure: the engine must never see an openai.* exception type, a
    connection error, a rate-limit error, or anything else vendor-specific."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        reply_model: str | None = None,
        extraction_model: str | None = None,
        client: AsyncOpenAI | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        base = model or os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)
        self._reply_model = reply_model or base
        self._extraction_model = extraction_model or base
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
        briefing: dict[str, str] | None = None,
        passages: list[Passage] | None = None,
        workflow: WorkflowDefinition,
        language: str = DEFAULT_LANGUAGE,
    ) -> AsyncIterator[str]:
        """No tool_choice here on purpose: forcing a tool call suppresses
        natural text, and nothing could be spoken until the whole structured
        payload had been generated."""
        messages = messages_to_openai(
            transcript,
            build_reply_system_prompt(
                workflow,
                open_slots,
                known_slots,
                language=language,
                clarifications=clarifications,
                pending_confirmation=pending_confirmation,
                briefing=briefing,
                passages=passages,
            ),
        )
        try:
            stream = await self._client.chat.completions.create(
                model=self._reply_model,
                messages=messages,
                stream=True,
                extra_body=REPLY_ROUTING,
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
        briefing: dict[str, str] | None = None,
        candidate_slots: list[SlotDefinition] | None = None,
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
                briefing=briefing,
                candidate_slots=candidate_slots,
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
        messages.append({"role": "user", "content": _FINAL_INSTRUCTION})
        arguments = await self._call_tool(messages, _FINAL_TOOL, "submit_final_synthesis")
        try:
            return FinalSynthesis.model_validate(arguments)
        except ValidationError as exc:
            raise LLMFailure(f"malformed final synthesis from model: {exc}") from exc

    async def _call_tool(self, messages: list[dict], tool: dict, tool_name: str) -> dict:
        try:
            response = await self._client.chat.completions.create(
                model=self._extraction_model,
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
