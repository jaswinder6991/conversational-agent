from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from engine.events import ConversationEvent, EventType
from engine.exceptions import LLMFailure
from engine.llm import LLMProvider
from engine.schema import FinalSynthesis
from engine.state import ConversationState, Message
from engine.workflow import WorkflowDefinition


class FinalizationResult(BaseModel):
    output: dict[str, Any]
    synthesis: FinalSynthesis
    events: list[ConversationEvent] = Field(default_factory=list)
    synthesis_failed: bool = False


class FinalizationEngine:
    """Runs exactly once, when a conversation completes. Every output field
    except conversation_summary/sentiment comes from workflow.build_output,
    which reads only already-validated slot state — nothing is re-derived by
    an LLM call at the end.

    Consequently the *valuable* half of the output — the validated slot values
    HR actually needs — never depends on the final LLM call succeeding. If
    generate_final_synthesis fails, the structured output is still produced and
    stored; only the prose summary/sentiment degrade, and a
    FINAL_SYNTHESIS_FAILED event records that they did. An empty
    conversation_summary is the durable marker that synthesis is re-runnable."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def finalize(
        self,
        state: ConversationState,
        workflow: WorkflowDefinition,
        transcript: list[Message],
    ) -> FinalizationResult:
        structured = workflow.build_output(state)
        events: list[ConversationEvent] = []
        synthesis_failed = False

        try:
            synthesis = await self._llm.generate_final_synthesis(
                transcript=transcript, state=state, workflow=workflow
            )
        except LLMFailure as exc:
            # Never propagates. The conversation is already marked complete by
            # this point, so raising here would strand it: complete, no
            # structured output, and no path to retry (the views refuse to
            # re-run a completed conversation).
            synthesis_failed = True
            synthesis = FinalSynthesis(conversation_summary="", sentiment="neutral")
            events.append(
                ConversationEvent(
                    conversation_id=state.conversation_id,
                    turn_index=state.turn_index,
                    event_type=EventType.FINAL_SYNTHESIS_FAILED,
                    detail={"error": str(exc)},
                )
            )

        final_output = structured.model_copy(
            update={
                "conversation_summary": synthesis.conversation_summary,
                "sentiment": synthesis.sentiment,
            }
        )
        return FinalizationResult(
            output=final_output.model_dump(mode="json"),
            synthesis=synthesis,
            events=events,
            synthesis_failed=synthesis_failed,
        )
