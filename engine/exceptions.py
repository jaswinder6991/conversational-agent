class LLMFailure(Exception):
    """Raised by an LLMProvider when it cannot produce a valid structured result
    (network error, malformed response, missing tool call, etc). Callers of
    LLMProvider must never let a vendor-specific exception escape as anything
    other than this — TurnEngine catches only this type and never crashes on it."""


class ValidationFailure(Exception):
    """Raised by a slot's validate_value callable when an extracted value fails
    validation. Caught internally by TurnEngine; never propagates to callers."""
