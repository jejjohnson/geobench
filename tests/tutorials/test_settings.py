"""The settings of the reports: how they are read, and that DVC knows about them."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from geobench.tutorials.settings import read_settings


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "reports"
REPORTS = sorted(file.stem for file in CONFIGS.glob("*.yaml"))


def test_read_settings_takes_the_section_of_the_script(tmp_path: Path) -> None:
    folder = tmp_path / "configs" / "reports"
    folder.mkdir(parents=True)
    (folder / "gp-a.yaml").write_text("fit: {sizes: [1, [2, 3]], more: {a: [4]}}\n")
    script = tmp_path / "reports" / "gp-a" / "fit.py"
    assert read_settings(script) == {"sizes": (1, (2, 3)), "more": {"a": (4,)}}
    with pytest.raises(KeyError, match="no section 'draw'"):
        read_settings(script.with_name("draw.py"))
    with pytest.raises(FileNotFoundError):
        read_settings(tmp_path / "reports" / "gp-b" / "fit.py")


def reads_settings(script: Path) -> bool:
    return "read_settings(__file__)" in script.read_text(encoding="utf-8")


def package_files(script: Path) -> set[Path]:
    """The package's modules that a script imports, but the one that reads settings,
    whose result DVC follows as params, and the downloader, which changes no number."""
    found = set()
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("geob"):
            found.add(ROOT / "src" / f"{node.module.replace('.', '/')}.py")
    known = {ROOT / "src/geobench/tutorials/settings.py"}
    known.add(ROOT / "src/geobench/core/download.py")
    return {file for file in found - known if file.is_file()}


@pytest.mark.parametrize("report", REPORTS)
def test_the_settings_a_script_reads_are_there(report: str) -> None:
    sections = yaml.safe_load((CONFIGS / f"{report}.yaml").read_text(encoding="utf-8"))
    for name, section in sections.items():
        script = ROOT / "reports" / report / f"{name}.py"
        assert reads_settings(script), f"{script} does not read its section"
        used = re.findall(r'\bCONFIG\["(\w+)"\]', script.read_text(encoding="utf-8"))
        assert set(used) <= set(section), f"{report}/{name}"


def stages(report: str) -> dict[str, dict[str, Any]]:
    file = ROOT / "reports" / report / "dvc.yaml"
    listed = yaml.safe_load(file.read_text(encoding="utf-8"))["stages"]
    return {name: stage.get("do", stage) for name, stage in listed.items()}


@pytest.mark.parametrize("report", REPORTS)
def test_a_stage_declares_its_settings_and_package_code(report: str) -> None:
    folder = ROOT / "reports" / report
    for name, stage in stages(report).items():
        deps = {(folder / dep).resolve() for dep in stage["deps"] if "$" not in dep}
        declared = {
            ((folder / file).resolve().stem, section)
            for params in stage.get("params", [])
            for file, sections in params.items()
            for section in sections
        }
        for script in (dep for dep in deps if dep.suffix == ".py"):
            if script.parent.parent != ROOT / "reports":
                continue
            if reads_settings(script):
                assert (script.parent.name, script.stem) in declared, f"{name}: params"
            missing = package_files(script) - deps
            assert not missing, f"{name}: {script.name} imports {missing}"
