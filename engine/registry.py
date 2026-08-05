from __future__ import annotations

from engine.workflow import WorkflowDefinition


class WorkflowRegistry:
    """Name -> WorkflowDefinition lookup. Workflows register themselves;
    the engine never imports a concrete workflow module directly."""

    def __init__(self) -> None:
        self._workflows: dict[str, WorkflowDefinition] = {}

    def register(self, workflow: WorkflowDefinition) -> None:
        if workflow.name in self._workflows:
            raise ValueError(f"workflow '{workflow.name}' already registered")
        self._workflows[workflow.name] = workflow

    def get(self, name: str) -> WorkflowDefinition:
        try:
            return self._workflows[name]
        except KeyError:
            raise KeyError(f"unknown workflow '{name}'") from None

    def names(self) -> list[str]:
        return list(self._workflows)


registry = WorkflowRegistry()
