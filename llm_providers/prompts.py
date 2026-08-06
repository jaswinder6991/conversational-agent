from __future__ import annotations

from datetime import date

from engine.knowledge import Passage
from engine.schema import KnownSlot
from engine.state import Message
from engine.workflow import SlotDefinition, WorkflowDefinition

_ROLE_MAP = {"agent": "assistant", "user": "user", "system": "system"}


def _open_slots_block(
    open_slots: list[SlotDefinition], clarifications: dict[str, str] | None = None
) -> str:
    """The outstanding questions, and — for any that was just rejected — what
    was wrong with the last answer.

    A slot whose value fails validation goes to NEEDS_CLARIFICATION, which is
    still open, so without the second half it would render identically to a
    slot nobody has asked about yet — and the model would re-ask the same
    question in the same words until the slot is DEFERRED."""
    clarifications = clarifications or {}
    lines = []
    for slot in open_slots:
        lines.append(f"- {slot.name}: {slot.description}")
        reason = clarifications.get(slot.name)
        if reason:
            lines.append(
                f"  You already tried to record this and it did not stick: {reason}. "
                "Ask again, but say briefly what the problem was instead of "
                "repeating the question word for word."
            )
    return "\n".join(lines)


def _readback_block(
    open_slots: list[SlotDefinition], pending_confirmation: dict[str, str] | None = None
) -> str:
    """Slots where being able to prove the shape is right isn't the same as
    being able to prove the value is. See `SlotDefinition.readback`.

    A value already recorded and still unconfirmed gets a stronger instruction
    than one not yet given: the engine is holding the conversation open for
    exactly this, so the reply has to actually do it."""
    pending = pending_confirmation or {}
    if pending:
        return "\n\n" + " ".join(
            f"You have recorded {name} as {value!r} and have not confirmed it yet. "
            "If their latest message already confirms it, acknowledge briefly and "
            "move on to whatever is still outstanding. Otherwise read it back to "
            "them now, the way a person reads a number aloud — in small groups, "
            "not as one run of digits — ask them to confirm it, and do nothing "
            "else this turn."
            for name, value in pending.items()
        )

    names = [slot.name for slot in open_slots if slot.readback]
    if not names:
        return ""
    return (
        "\n\nOnce the user gives you a value for any of "
        + ", ".join(names)
        + ", repeat it back to them once and ask them to confirm it before you move "
        "on. Say it in the way a person would read it aloud, in groups, not as one "
        "run of digits."
    )


def _briefing_block(briefing: dict[str, str] | None) -> str:
    """What the organisation already knew before the conversation started.

    Distinct from the known-slots block, which is what the *employee* has said
    so far. This is what was on file before they picked up, and the agent has
    to be able to say it out loud — "what date have you got for me?" is a
    question about seed context, and without this the agent answers that it
    doesn't know something it was handed at conversation start."""
    if not briefing:
        return ""
    lines = "\n".join(f"- {label}: {value}" for label, value in briefing.items())
    return (
        "\n\nWhat we already have on file (you may tell the employee any of this "
        "if they ask; it is what our records say, not something they have "
        f"confirmed today):\n{lines}"
    )


def _passages_block(passages: list[Passage] | None) -> str:
    """Knowledge-base extracts, and strict rules about using them.

    Three instructions, each earning its place. *Only* these extracts, because
    the failure this exists to prevent is a fluent guess about somebody's sick
    leave. *Say where it came from*, because a policy claim a caller cannot
    trace is worth little. And *return to the question*, because a good
    grounded answer that abandons the check-in has traded one failure for
    another — the employee has to be brought back to what was being asked."""
    if not passages:
        return ""
    extracts = "\n\n".join(f"[{p.source}]\n{p.content}" for p in passages)
    return (
        "\n\nThe employee may be asking about policy. If they are, answer using "
        "ONLY the extracts below and mention which document it came from. If "
        "they do not cover it, say you'll have someone follow up rather than "
        "guessing. Keep it to a sentence or two, then return to what you were "
        f"asking about — do not read the policy at them.\n\n{extracts}"
    )


def _known_slots_block(known_slots: list[KnownSlot]) -> str:
    if not known_slots:
        return ""
    lines = []
    for slot in known_slots:
        if slot.already_answered:
            lines.append(f"- {slot.name}: currently recorded as {slot.value!r} — {slot.description}")
        else:
            lines.append(f"- {slot.name}: still unanswered, stop asking — {slot.description}")
    return "\n".join(lines)


def _today_block(today: date | None) -> str:
    """Ground relative dates. A model cannot know what day it is and anchors
    on its training data instead, resolving "the 1st of September" to a year
    already gone. Both halves of a turn get this: extraction resolves the
    date, the reply speaks it back and reasons about whether it is soon."""
    today = today or date.today()
    return (
        f"Today's date is {today.isoformat()}. Resolve every relative or partial "
        "date against it — 'next Tuesday', 'the 15th', 'the 1st of September'. A "
        "date with no year means the next occurrence of it, never one in the past."
    )


_LANGUAGE_NAMES = {"en": "English", "es": "Spanish"}

# Operators read the summary and the structured record; employees have the
# conversation. Those are different audiences and get different languages —
# see `build_final_system_prompt`.
OPERATOR_LANGUAGE = "English"


def _language_name(code: str) -> str:
    """Fall back to the raw code rather than to English. A model given an
    unrecognised code still does something reasonable with 'pt-BR'; silently
    substituting English would make an unsupported language look supported."""
    return _LANGUAGE_NAMES.get(code, code)


def _speak_language_block(language: str) -> str:
    return (
        f"Speak {_language_name(language)}. Use it for the entire reply, including "
        "dates and numbers, and match the user's register — if they write informally, "
        "reply informally. If the user switches language mid-conversation, follow them."
    )


def build_reply_system_prompt(
    workflow: WorkflowDefinition,
    open_slots: list[SlotDefinition],
    known_slots: list[KnownSlot] | None = None,
    today: date | None = None,
    language: str = "en",
    clarifications: dict[str, str] | None = None,
    pending_confirmation: dict[str, str] | None = None,
    briefing: dict[str, str] | None = None,
    passages: list[Passage] | None = None,
) -> str:
    """Prompt for the *spoken* half of a turn. Says nothing about tools or
    schemas — this call streams plain prose straight into TTS, and any mention
    of structured output just invites the model to narrate JSON."""
    known = _known_slots_block(known_slots or [])
    known_section = (
        f"\n\nAlready confirmed with the employee — do not ask about these again:\n{known}"
        if known
        else ""
    )
    return (
        f"{workflow.objective}\n\n"
        f"{_speak_language_block(language)}\n\n"
        f"{_today_block(today)}\n\n"
        "Recorded dates are ISO year-month-day: 2026-09-08 is September 8th, never "
        "August 9th. When you say a date aloud, always name the month — never read "
        "it as bare numbers. A numeric date from the user like 09/08 is ambiguous, "
        "so read your interpretation back with the month named and let them correct "
        "it. Do not state a date's weekday or how far away it is ('next Monday', "
        "'the day after tomorrow') — say the date itself and move on.\n\n"
        "You still need to find out (the conversation cannot end while any of "
        "these remain):\n"
        f"{_open_slots_block(open_slots, clarifications)}"
        f"{known_section}"
        f"{_briefing_block(briefing)}"
        f"{_passages_block(passages)}"
        f"{_readback_block(open_slots, pending_confirmation)}\n\n"
        "Reply with your next spoken turn only — one or two short, warm, natural "
        "sentences. This is read aloud, so use no markdown, no bullet points, no "
        "lists and no headings. Ask about at most two of the outstanding items at "
        "once. If the user just corrected something, acknowledge the correction "
        "briefly. Do not summarise everything back to them unless the "
        "conversation is finished.\n\n"
        "The conversation is not finished while anything above is still to find "
        "out: do not say goodbye, wrap up, or thank them for confirming everything "
        "— if the user starts wrapping up, ask about a remaining item instead."
    )


def build_extraction_system_prompt(
    workflow: WorkflowDefinition,
    open_slots: list[SlotDefinition],
    known_slots: list[KnownSlot] | None = None,
    today: date | None = None,
    language: str = "en",
    clarifications: dict[str, str] | None = None,
    pending_confirmation: dict[str, str] | None = None,
    briefing: dict[str, str] | None = None,
    candidate_slots: list[SlotDefinition] | None = None,
) -> str:
    """Prompt for the *structured* half of a turn. Runs off the critical path
    against the same transcript, and is the only call that emits a tool call.

    It gets the briefing too, because an answer can be relative to it: "same
    date as planned" or "no change" only resolve to a value if the model can
    see what was on file."""
    known = _known_slots_block(known_slots or [])
    known_section = (
        "\n\nYou already have the following on file. Only include one of these if the "
        "user's latest message explicitly corrects, revises, or volunteers a new value "
        "for it — for example revising a date they gave earlier. Otherwise leave them "
        f"out entirely:\n{known}"
        if known
        else ""
    )
    candidate_section = (
        "\n\nThese are follow-ups that only apply once one of the questions above is "
        "answered a particular way. The user often answers a question and its follow-up "
        "in one sentence, so report them when that happens; anything that turns out not "
        "to apply is discarded, and reporting one costs nothing:\n"
        f"{_open_slots_block(candidate_slots, None)}"
        if candidate_slots
        else ""
    )
    confirmation_section = "".join(
        f"\n\nThe agent has just read {name} back as {value!r} for confirmation. A bare "
        "yes/no or 'that's right' in the latest message refers to that read-back — it "
        "is not an answer to any other slot, and confirming an unchanged value needs "
        "no extraction at all."
        for name, value in (pending_confirmation or {}).items()
    )
    return (
        f"{workflow.objective}\n\n"
        f"The conversation is being held in {_language_name(language)}. Dates and yes/no "
        "answers are normalised regardless of language — an ISO date is an ISO date, and "
        "'sí' is true. Free-text values stay in the user's own words; do not translate "
        "them.\n\n"
        "If the user has switched to a different language, or asked you to switch, set "
        "the tool's `language` field to the new ISO 639-1 code. Leave it out otherwise — "
        "a single foreign word or a name is not a switch.\n\n"
        f"{_today_block(today)}\n\n"
        "Your only job right now is to record what the user's latest message told you. "
        "Do not write a reply — another call handles that.\n\n"
        "Still outstanding (the user may answer more than one at once, or answer "
        "something they weren't asked yet — only report what they actually said):\n"
        f"{_open_slots_block(open_slots, clarifications)}"
        f"{candidate_section}"
        f"{known_section}"
        f"{_briefing_block(briefing)}"
        f"{confirmation_section}\n\n"
        "Call the submit_slot_extractions tool. Report ONLY the slots the user's latest "
        "message actually addressed — leaving a slot out is the normal case, not a "
        "failure. Never report a slot the user simply hasn't been asked about yet: "
        "'unresolved' means their latest message tried to answer it and could not be "
        "pinned down, not that the answer is still missing. Never re-derive a value "
        "from earlier messages — what is on file stays as it is unless the latest "
        "message changes it. For each slot the latest message addressed, set resolution "
        "to 'answered' with a value, 'unresolved' if it was ambiguous, or 'refused' if "
        "they explicitly declined. Do not "
        "guess a value you don't have. Whenever resolution is 'answered' you MUST also "
        "set value — true/false for yes/no slots, an ISO YYYY-MM-DD string for dates. An "
        "'answered' extraction with a null value is thrown away. A direct yes/no answer "
        "still counts as 'answered' even when the user immediately adds detail in the "
        "same sentence — e.g. 'Yes, I can't stand for long periods' answers a yes/no "
        "accommodation question AND gives the accommodation detail; extract both if both "
        "slots are listed above. Don't mark a slot 'unresolved' just because the sentence "
        "contains more than a bare yes/no.\n\n"
        "The value of a yes/no slot is ALWAYS true or false, never a phrase. Someone who "
        "describes the thing is answering yes to whether they need it: 'I can't lift "
        "anything heavy for a few weeks' is true for a yes/no accommodation slot, not the "
        "text. Judge the boolean from what they meant rather than defaulting to yes — 'my "
        "doctor hasn't signed me off yet' is false for a yes/no clearance slot. If the "
        "detail has no slot of its own listed above, report the boolean and let the detail "
        "go; it will be asked for separately. Putting the phrase in the yes/no slot loses "
        "both halves, because the value is rejected and the follow-up question never opens."
    )


def build_final_system_prompt(workflow: WorkflowDefinition) -> str:
    return (
        f"{workflow.objective}\n\n"
        "The conversation above is now complete. Call the submit_final_synthesis tool with a "
        "brief, factual summary of what was discussed and an overall sentiment classification "
        f"for the employee's tone (positive, neutral, or negative).\n\n"
        f"Write the summary in {OPERATOR_LANGUAGE}, even when the conversation was held in "
        "another language. It is read by an operations team, not by the employee, and a "
        "queue of summaries in mixed languages is not triageable."
    )


def messages_to_openai(transcript: list[Message], system_prompt: str) -> list[dict]:
    formatted = [{"role": "system", "content": system_prompt}]
    for message in transcript:
        formatted.append({"role": _ROLE_MAP[message.role], "content": message.content})
    return formatted
