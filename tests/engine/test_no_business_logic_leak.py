from __future__ import annotations

import ast
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent.parent / "engine"
FORBIDDEN_PREFIXES = ("workflows", "llm_providers", "chat", "voice", "persistence_django")


def _imported_top_level_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def test_engine_never_imports_business_specific_modules():
    """The engine executes workflows without containing business-specific
    logic — enforced mechanically, not just by convention. If this ever
    fails, a workflow/provider/UI concern leaked into the platform layer."""
    violations: dict[str, set[str]] = {}
    for py_file in ENGINE_DIR.rglob("*.py"):
        imported = _imported_top_level_modules(py_file)
        bad = {m for m in imported if m in FORBIDDEN_PREFIXES}
        if bad:
            violations[str(py_file.relative_to(ENGINE_DIR.parent))] = bad

    assert not violations, f"engine/ must not import business-specific modules: {violations}"
