from asgiref.sync import async_to_sync
from django.core.management.base import BaseCommand

from engine.registry import registry
from engine.state import ConversationState, Message
from engine.turn import TurnEngine
from llm_providers.factory import get_llm_provider
from persistence_django.store import DjangoPersistenceStore

DEFAULT_WORKFLOW = "employee_return_v1"


class Command(BaseCommand):
    help = "Create one started conversation and print the URL to open it."

    def add_arguments(self, parser):
        parser.add_argument("--employee-name", default="David")
        parser.add_argument(
            "--workflow",
            default=DEFAULT_WORKFLOW,
            help="employee_return_v1 (default) or internal_mobility_v1.",
        )
        parser.add_argument(
            "--language",
            default="en",
            help="Conversation language: 'en' (default) or 'es'.",
        )
        parser.add_argument(
            "--expected-return-date",
            default=None,
            help="employee_return only. ISO date (YYYY-MM-DD). Omit to only ever see "
            "return_status 'scheduled'/'unknown'; set it and then answer with a "
            "different date mid-conversation to see 'delayed'.",
        )
        parser.add_argument(
            "--current-location",
            default="Berlin",
            help="internal_mobility only. Where the employee works today.",
        )
        parser.add_argument(
            "--new-location",
            default="Lisbon",
            help="internal_mobility only. The office being opened.",
        )

    def handle(self, *args, **options):
        workflow = registry.get(options["workflow"])
        engine = TurnEngine(llm=get_llm_provider())
        store = DjangoPersistenceStore()

        # Seed context is per-workflow, so build it from what the chosen
        # workflow's opening message actually needs rather than passing
        # everything to everything.
        context = {"employee_name": options["employee_name"], "language": options["language"]}
        if workflow.name == "internal_mobility_v1":
            context["current_location"] = options["current_location"]
            context["new_location"] = options["new_location"]
        elif options["expected_return_date"]:
            context["expected_return_date"] = options["expected_return_date"]

        state = ConversationState(workflow_name=workflow.name, context=context)
        outcome = engine.start(state, workflow)
        async_to_sync(store.create_conversation)(
            outcome.new_state, Message(role="agent", content=outcome.agent_message)
        )

        conversation_id = outcome.new_state.conversation_id
        self.stdout.write(self.style.SUCCESS(f"Created conversation {conversation_id}"))
        self.stdout.write(f"  workflow: {workflow.name}   language: {options['language']}")
        self.stdout.write(f"Open it at: http://localhost:8000/chat/{conversation_id}/")
        self.stdout.write(
            f"Or continue it by voice: python -m voice.bot --conversation-id {conversation_id}"
        )
