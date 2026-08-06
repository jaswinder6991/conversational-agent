"""Second workflow, added to prove the first claim this codebase makes: that a
workflow is a typed Python object and adding one touches nothing under
`engine/`.

It is five files and no engine changes — slot definitions, the site list, an
output model, this definition, and one line in `chat/apps.py` to import it. The
two workflows share nothing but `workflows/common.py` (validators) and the
platform itself.

It also exercises the branch mechanism in a direction the first workflow does
not: `decline_reason` opens when `open_to_transfer` is *False*, where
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
        "You are contacting an existing employee about moving to one of the company's "
        "other sites in the same city. Several sites are taking people on and the company "
        "would rather move someone who wants the change than hire from outside. Be warm, "
        "brief, and completely low-pressure — this is an offer, not a request, and 'no' is "
        "a perfectly good answer that costs them nothing. The practical questions are the "
        "ones that matter here: which site, how far they are willing to travel, and what "
        "would need to be true for it to work. If they decline, accept it immediately and "
        "ask once, lightly, whether there's a reason worth passing on; if they'd rather not "
        "say, move on. If they answer something you haven't asked yet, take it."
    ),
    slots=INTERNAL_MOBILITY_SLOTS,
    context_labels={
        "employee_name": "The employee you are speaking to",
        "current_site": "The site they work at today",
        "city": "The city all of these sites are in",
    },
    # The greeting deliberately does not enumerate the sites. It cannot exclude
    # the one the employee already works at — `opening_message` formats a static
    # template against `context`, and building a per-conversation list would put
    # a fifth workflow-specific key into an already untyped dict. Naming all
    # four including their own reads as a script that isn't listening.
    #
    # Nothing is lost by holding them back: `preferred_site`'s description
    # carries the list, so the agent offers the real options in its first reply
    # — which is the better moment for them anyway, once the person has said
    # they're interested rather than before they've said anything.
    opening_messages={
        "en": (
            "Hi {employee_name}, we're taking people on at a few of our other "
            "{city} sites, and I'm checking in with the team at {current_site} "
            "to see if a move would suit anyone. No pressure either way — do "
            "you have a couple of minutes?"
        ),
        "es": (
            "Hola {employee_name}, estamos ampliando plantilla en otros centros "
            "nuestros de {city} y estoy hablando con el equipo de {current_site} "
            "por si a alguien le interesa cambiar. Sin ningún compromiso — "
            "¿tienes un par de minutos?"
        ),
    },
    build_output=build_output,
)

registry.register(INTERNAL_MOBILITY_WORKFLOW)
