"""Second workflow, added to prove the first claim this codebase makes: that a
workflow is a typed Python object and adding one touches nothing under
`engine/`.

It is four files and no engine changes — slot definitions, an output model, this
definition, and one line in `chat/apps.py` to import it. The two workflows share
nothing but `workflows/common.py` (validators) and the platform itself.

It also exercises the branch mechanism in a direction the first workflow does
not: `decline_reason` opens when `open_to_relocation` is *False*, where
`employee_return`'s `accommodation_details` opens when its parent is True. The
engine has no idea either of those is happening — it re-evaluates predicates and
flips `NOT_APPLICABLE` in whichever direction they moved.
"""

from __future__ import annotations

from engine.registry import registry
from engine.workflow import WorkflowDefinition
from workflows.internal_mobility.output import build_output
from workflows.internal_mobility.slots import INTERNAL_MOBILITY_SLOTS

INTERNAL_MOBILITY_WORKFLOW = WorkflowDefinition(
    name="internal_mobility_v1",
    objective=(
        "You are contacting an existing employee about an internal move. The company is "
        "opening a new office and wants to know who would genuinely like to relocate there, "
        "rather than backfilling their current role from outside. Be warm, brief, and "
        "completely low-pressure — this is an offer, not a request, and 'no' is a perfectly "
        "good answer that costs them nothing. If they decline, accept it immediately and ask "
        "once, lightly, whether there's a reason worth passing on; if they'd rather not say, "
        "move on. If they answer something you haven't asked yet, take it."
    ),
    slots=INTERNAL_MOBILITY_SLOTS,
    opening_messages={
        "en": (
            "Hi {employee_name}, we're opening a new office in {new_location} and I'm "
            "checking in with people in {current_location} to see who might be interested "
            "in moving there. No pressure either way — do you have a couple of minutes?"
        ),
        "es": (
            "Hola {employee_name}, vamos a abrir una nueva oficina en {new_location} y "
            "estoy hablando con personas en {current_location} para saber quién podría "
            "estar interesado en mudarse. Sin ningún compromiso — ¿tienes un par de minutos?"
        ),
    },
    build_output=build_output,
)

registry.register(INTERNAL_MOBILITY_WORKFLOW)
