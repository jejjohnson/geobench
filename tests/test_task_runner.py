"""pixi is the one task runner, with the stack's task names (GeoStack's rule B3).

The rule is in geostack's ``docs/design/testing_strategy.md``: the same name does
the same thing in every repository, each repository has one runner, and none has
a Makefile.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
#: the names every repository of the stack shares
SHARED = {"test", "lint", "format", "format-check", "typecheck", "docs", "docs-serve"}
#: what Claude Code, Copilot and Codex read
AGENT_FILES = (
    *("AGENTS.md", "CLAUDE.md", ".github/copilot-instructions.md"),
    *(".github/instructions/*.md", ".claude/**/*.md"),
)


def test_pixi_has_the_shared_tasks() -> None:
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    features = tool["pixi"]["feature"].values()
    tasks = set(tool["pixi"]["tasks"]).union(*(f.get("tasks", {}) for f in features))
    assert tasks >= SHARED, f"no pixi task {sorted(SHARED - tasks)}"
    assert "poe" not in tool
    assert not (ROOT / "Makefile").exists()


def test_agent_files_do_not_ask_for_make() -> None:
    command = re.compile(rf"(?:^|`)\s*make ({'|'.join(sorted(SHARED))})\b", re.M)
    found = [
        f"{file.relative_to(ROOT)}: make {name}"
        for pattern in AGENT_FILES
        for file in sorted(ROOT.glob(pattern))
        for name in command.findall(file.read_text(encoding="utf-8"))
    ]
    assert found == []
