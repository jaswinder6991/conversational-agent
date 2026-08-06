from __future__ import annotations

import json

import pytest

from engine.exceptions import LLMFailure
from engine.state import Message
from llm_providers.openrouter_provider import OpenRouterLLMProvider
from tests.llm_providers.conftest import (
    FakeChatCompletions,
    FakeOpenAIClient,
    FakeStreamingCompletions,
    make_no_tool_call_response,
    make_tool_call_response,
)


def _provider(client) -> OpenRouterLLMProvider:
    return OpenRouterLLMProvider(api_key="test-key", model="test/model", client=client)


async def test_extract_slots_parses_a_valid_tool_call(tiny_workflow):
    args = json.dumps(
        {"slot_extractions": [{"slot_name": "confirmed", "value": True, "resolution": "answered"}]}
    )
    completions = FakeChatCompletions(response=make_tool_call_response(args))
    provider = _provider(FakeOpenAIClient(completions))

    extractions = await provider.extract_slots(
        transcript=[Message(role="user", content="yes")],
        open_slots=tiny_workflow.slots,
        known_slots=[],
        workflow=tiny_workflow,
    )

    assert extractions.slot_extractions[0].slot_name == "confirmed"
    assert extractions.slot_extractions[0].value is True
    # Omitted by the model entirely, which is the common case and must read as
    # "language unchanged" rather than as a switch to nothing.
    assert extractions.language is None
    assert completions.calls[0]["model"] == "test/model"


async def test_extraction_forces_the_tool_call(tiny_workflow):
    """Left optional, smaller models skip extraction entirely — we watched one
    omit slot_extractions outright. It stays forced, which is affordable only
    because this call is off the critical path."""
    args = json.dumps({"slot_extractions": []})
    completions = FakeChatCompletions(response=make_tool_call_response(args))
    provider = _provider(FakeOpenAIClient(completions))

    await provider.extract_slots(
        transcript=[Message(role="user", content="yes")],
        open_slots=tiny_workflow.slots,
        known_slots=[],
        workflow=tiny_workflow,
    )

    assert completions.calls[0]["tool_choice"]["function"]["name"] == "submit_slot_extractions"


async def test_stream_reply_yields_chunks_and_never_forces_a_tool(tiny_workflow):
    """The reply call must NOT set tool_choice: forcing a tool call suppresses
    natural text, which is exactly what stopped anything being spoken until the
    whole structured payload had been generated."""
    completions = FakeStreamingCompletions(chunks=["Hi ", "there", None, "!"])
    provider = _provider(FakeOpenAIClient(completions))

    chunks = [
        chunk
        async for chunk in provider.stream_reply(
            transcript=[Message(role="user", content="yes")],
            open_slots=tiny_workflow.slots,
            known_slots=[],
            workflow=tiny_workflow,
        )
    ]

    assert "".join(chunks) == "Hi there!"
    assert completions.calls[0]["stream"] is True
    assert "tool_choice" not in completions.calls[0]
    assert "tools" not in completions.calls[0]


async def test_stream_reply_wraps_sdk_errors_as_llmfailure(tiny_workflow):
    completions = FakeStreamingCompletions(chunks=[], exception=ConnectionError("network is down"))
    provider = _provider(FakeOpenAIClient(completions))

    with pytest.raises(LLMFailure):
        async for _ in provider.stream_reply(
            transcript=[Message(role="user", content="yes")],
            open_slots=tiny_workflow.slots,
            known_slots=[],
            workflow=tiny_workflow,
        ):
            pass


async def test_sdk_exception_is_wrapped_as_llmfailure(tiny_workflow):
    completions = FakeChatCompletions(exception=ConnectionError("network is down"))
    provider = _provider(FakeOpenAIClient(completions))

    with pytest.raises(LLMFailure):
        await provider.extract_slots(
            transcript=[Message(role="user", content="yes")],
            open_slots=tiny_workflow.slots,
            known_slots=[],
            workflow=tiny_workflow,
        )


async def test_missing_tool_call_raises_llmfailure(tiny_workflow):
    completions = FakeChatCompletions(response=make_no_tool_call_response())
    provider = _provider(FakeOpenAIClient(completions))

    with pytest.raises(LLMFailure):
        await provider.extract_slots(
            transcript=[Message(role="user", content="yes")],
            open_slots=tiny_workflow.slots,
            known_slots=[],
            workflow=tiny_workflow,
        )


async def test_malformed_json_arguments_raise_llmfailure(tiny_workflow):
    completions = FakeChatCompletions(response=make_tool_call_response("not valid json"))
    provider = _provider(FakeOpenAIClient(completions))

    with pytest.raises(LLMFailure):
        await provider.extract_slots(
            transcript=[Message(role="user", content="yes")],
            open_slots=tiny_workflow.slots,
            known_slots=[],
            workflow=tiny_workflow,
        )


async def test_schema_mismatch_raises_llmfailure(tiny_workflow):
    # 'resolution' is required, and 'maybe' is not one of its allowed values
    args = json.dumps(
        {"slot_extractions": [{"slot_name": "confirmed", "value": True, "resolution": "maybe"}]}
    )
    completions = FakeChatCompletions(response=make_tool_call_response(args))
    provider = _provider(FakeOpenAIClient(completions))

    with pytest.raises(LLMFailure):
        await provider.extract_slots(
            transcript=[Message(role="user", content="yes")],
            open_slots=tiny_workflow.slots,
            known_slots=[],
            workflow=tiny_workflow,
        )


async def test_generate_final_synthesis_parses_a_valid_tool_call(tiny_workflow):
    args = json.dumps({"conversation_summary": "All good.", "sentiment": "positive"})
    completions = FakeChatCompletions(response=make_tool_call_response(args))
    provider = _provider(FakeOpenAIClient(completions))

    from engine.state import ConversationState

    synthesis = await provider.generate_final_synthesis(
        transcript=[Message(role="user", content="yes")],
        state=ConversationState(workflow_name=tiny_workflow.name),
        workflow=tiny_workflow,
    )
    assert synthesis.conversation_summary == "All good."
    assert synthesis.sentiment == "positive"


async def test_final_synthesis_never_ends_on_an_assistant_message(tiny_workflow):
    """Anthropic reads a trailing assistant message as a prefill to continue,
    and the Claude 5 models reject it outright. Synthesis is the one call whose
    transcript ends with the agent (it runs after the closing line, unlike
    extraction, which runs while the reply is still streaming), so it is the
    only one that can hit this. It failed silently for a while — finalization
    degrades to an empty summary rather than raising — which is exactly why it
    is worth a test rather than a comment."""
    args = json.dumps({"conversation_summary": "Done.", "sentiment": "neutral"})
    completions = FakeChatCompletions(response=make_tool_call_response(args))
    provider = _provider(FakeOpenAIClient(completions))

    from engine.state import ConversationState

    await provider.generate_final_synthesis(
        transcript=[
            Message(role="user", content="yes"),
            Message(role="agent", content="Thanks, that's everything."),
        ],
        state=ConversationState(workflow_name=tiny_workflow.name),
        workflow=tiny_workflow,
    )

    assert completions.calls[0]["messages"][-1]["role"] == "user"


async def test_only_the_reply_is_routed_by_latency(tiny_workflow):
    """OpenRouter balances on price by default, which on a live call shows up
    as an inconsistent pause before the agent speaks. Routing the reply by
    latency fixes that, but it must not reach extraction: that call forces a
    tool choice, provider support for forcing varies, and a fallback to one
    that ignores it would corrupt the record instead of merely being slow."""
    completions = FakeStreamingCompletions(chunks=["Hi"])
    provider = _provider(FakeOpenAIClient(completions))
    async for _ in provider.stream_reply(
        transcript=[Message(role="user", content="yes")],
        open_slots=tiny_workflow.slots,
        known_slots=[],
        workflow=tiny_workflow,
    ):
        pass
    assert completions.calls[0]["extra_body"]["provider"]["sort"] == "latency"

    extraction = FakeChatCompletions(
        response=make_tool_call_response(json.dumps({"slot_extractions": []}))
    )
    provider = _provider(FakeOpenAIClient(extraction))
    await provider.extract_slots(
        transcript=[Message(role="user", content="yes")],
        open_slots=tiny_workflow.slots,
        known_slots=[],
        workflow=tiny_workflow,
    )
    assert "extra_body" not in extraction.calls[0]
