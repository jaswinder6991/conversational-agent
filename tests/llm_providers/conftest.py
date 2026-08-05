from __future__ import annotations

from types import SimpleNamespace

import pytest

from engine.exceptions import ValidationFailure
from engine.workflow import SlotDefinition, WorkflowDefinition


def _bool_validator(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("yes", "no"):
        return value.strip().lower() == "yes"
    raise ValidationFailure("expected bool")


@pytest.fixture
def tiny_workflow() -> WorkflowDefinition:
    from pydantic import BaseModel

    class TinyOutput(BaseModel):
        confirmed: bool | None = None
        conversation_summary: str = ""
        sentiment: str = "neutral"

    return WorkflowDefinition(
        name="tiny",
        objective="Ask one yes/no question.",
        slots=[SlotDefinition(name="confirmed", description="confirmed?", validate_value=_bool_validator)],
        opening_messages={"en": "Hi"},
        build_output=lambda state: TinyOutput(),
    )


class FakeToolCall:
    def __init__(self, arguments: str) -> None:
        self.function = SimpleNamespace(arguments=arguments)


class FakeChatCompletions:
    """Stand-in for `client.chat.completions` — returns a scripted response or
    raises a scripted exception, so OpenRouterLLMProvider is tested against a
    mocked HTTP/SDK boundary with no real network call. `create` is async to
    match AsyncOpenAI."""

    def __init__(self, response=None, exception: Exception | None = None) -> None:
        self._response = response
        self._exception = exception
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._exception is not None:
            raise self._exception
        return self._response


class FakeOpenAIClient:
    def __init__(self, completions: FakeChatCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def make_tool_call_response(arguments: str):
    message = SimpleNamespace(tool_calls=[FakeToolCall(arguments)])
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


def make_no_tool_call_response():
    message = SimpleNamespace(tool_calls=None)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


class FakeStream:
    """Async-iterable stand-in for a streaming chat completion."""

    def __init__(self, contents: list[str | None]) -> None:
        self._contents = contents

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for content in self._contents:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=content))]
            )


class FakeStreamingCompletions(FakeChatCompletions):
    """Returns a stream when `stream=True` (the reply call) and the scripted
    tool-call response otherwise (the extraction call) — so one fake can serve
    both halves of the split provider interface."""

    def __init__(self, chunks: list[str | None], response=None, exception=None) -> None:
        super().__init__(response=response, exception=exception)
        self._chunks = chunks

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._exception is not None:
            raise self._exception
        if kwargs.get("stream"):
            return FakeStream(self._chunks)
        return self._response
