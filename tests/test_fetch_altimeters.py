"""The command that the docstring of `scripts/fetch_altimeters.py` gives."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
#: Packages whose import has another name, and what `copernicusmarine` brings itself.
IMPORTED_AS = {"pyyaml": "yaml"}
BROUGHT = {"copernicusmarine", "numpy"}


def _imports(path: Path) -> set[str]:
    """The modules that a file imports, wherever in the file."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {name.name for name in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_the_documented_command_finds_every_import():
    script = ROOT / "scripts" / "fetch_altimeters.py"
    command = ast.get_docstring(ast.parse(script.read_text())) or ""
    listed = re.search(r"PYTHONPATH=src uvx --with (\S+)", command)
    assert listed, "the command has to put src/ on the path: uvx has no geobench"

    needed = _imports(script)
    for module in [name for name in needed if name.startswith("geobench.")]:
        needed |= _imports((ROOT / "src" / module.replace(".", "/")).with_suffix(".py"))
    needed = {name.split(".")[0] for name in needed} - set(sys.stdlib_module_names)

    held = {IMPORTED_AS.get(name, name) for name in listed[1].split(",")}
    assert needed <= held | BROUGHT | {"geobench"}
