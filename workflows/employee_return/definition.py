from __future__ import annotations

from engine.registry import registry
from engine.workflow import WorkflowDefinition
from workflows.employee_return.output import build_output
from workflows.employee_return.slots import EMPLOYEE_RETURN_SLOTS

EMPLOYEE_RETURN_WORKFLOW = WorkflowDefinition(
    name="employee_return_v1",
    objective=(
        "You are reaching out to a frontline employee ahead of their scheduled return from "
        "extended leave, to confirm their return date, medical clearance, any accommodation "
        "needs, and whether they'd like a manager callback. Be warm and brief. If the employee "
        "answers something you didn't ask yet, accept it — don't force a rigid order. If they "
        "seem unsure, refuse, or change the subject, don't push; note it and move on gently."
    ),
    slots=EMPLOYEE_RETURN_SLOTS,
    # Seeded at conversation start — HR already knows this before dialling.
    # Without these labels none of it reaches the model, and an employee asking
    # "what date have you got for me?" is told the agent doesn't know.
    context_labels={
        "employee_name": "The employee you are speaking to",
        "expected_return_date": (
            "The return date currently on file (they may confirm or revise it)"
        ),
    },
    opening_messages={
        "en": (
            "Hi {employee_name}, this is an automated check-in ahead of your return to work. "
            "Do you have a few minutes to confirm a few details?"
        ),
        "es": (
            "Hola {employee_name}, esta es una llamada automática antes de tu regreso al "
            "trabajo. ¿Tienes unos minutos para confirmar algunos detalles?"
        ),
    },
    build_output=build_output,
)

registry.register(EMPLOYEE_RETURN_WORKFLOW)
