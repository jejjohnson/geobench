"""The bench's results: what a run writes, and the files the pipeline committed."""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import json
import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml

from geobench.core import record
from geobench.core.task import task_of


REPOSITORY = Path(__file__).resolve().parents[2]
SCENARIOS = REPOSITORY / "configs" / "scenarios"
METRICS = REPOSITORY / "results" / "metrics" / "kb"
GEOSTACK = REPOSITORY / "references" / "geostack"


def _git(checkout: Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(checkout), *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


@dataclasses.dataclass
class Toy:
    variant: str
    passed: bool
    as_expected: bool
    error: float

    def scores(self) -> dict[str, float]:
        return {"error": self.error}


def test_outcome_metrics_counts_the_variants_that_behaved_as_expected():
    outcomes = [Toy("a", True, True, -0.2), Toy("b", True, False, 0.4)]
    metrics = record.outcome_metrics(outcomes)
    assert metrics["a.error"] == -0.2
    assert metrics["b.passed"] == 1.0
    assert metrics["b.as_expected"] == 0.0
    assert (metrics["variants"], metrics["as_expected"]) == (2.0, 1.0)


def test_summary_metrics_rejects_an_empty_measurement():
    with pytest.raises(ValueError, match="no measurements"):
        record.summary_metrics("error", [])


def test_write_metrics_refuses_anything_but_numbers(tmp_path):
    with pytest.raises(TypeError, match="plan is str"):
        record.write_metrics(tmp_path / "m.json", {"plan": "ime_flux"})


def test_written_files_read_back(tmp_path):
    record.write_metrics(tmp_path / "kb" / "m.json", {"a": 1.0, "b": 2})
    assert json.loads((tmp_path / "kb" / "m.json").read_text()) == {"a": 1.0, "b": 2}
    record.write_rows(tmp_path / "r.csv", [{"seed": 0, "error": -0.2}])
    with (tmp_path / "r.csv").open() as handle:
        assert list(csv.DictReader(handle)) == [{"seed": "0", "error": "-0.2"}]


def test_every_scenario_has_a_stage():
    stages = yaml.safe_load((REPOSITORY / "dvc.yaml").read_text())["stages"]
    names = (
        "kb_scenario",
        "kb_scenario_libraries",
        "kb_scenario_records",
        "kb_scenario_fields",
        "kb_scenario_fields_libraries",
        "kb_scenario_two_records",
        "kb_scenario_records_libraries",
    )
    listed = {scenario for name in names for scenario in stages[name]["foreach"]}
    assert listed == {path.stem for path in SCENARIOS.glob("*.yaml")}


@pytest.mark.parametrize("path", sorted(SCENARIOS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_scenario_names_its_card_and_keeps_a_repository_wide_id(path):
    scenario = yaml.safe_load(path.read_text())
    # The knowledge base names a scenario by its id alone (decision 5 of the structure
    # page), so the id is the file's name, which no other scenario can have.
    assert scenario["id"] == path.stem
    # A card id is a domain, a subject and a task: atm.ch4.emission.
    assert re.fullmatch(r"[a-z]+\.[a-z0-9]+\.[a-z]+", scenario["card"])


@pytest.mark.parametrize("path", sorted(SCENARIOS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_scenario_of_sea_level_maps_names_its_task(path):
    scenario = yaml.safe_load(path.read_text())
    if scenario["card"] not in ("ocn.ssh.map", "ocn.ssh.forecast"):
        assert "task" not in scenario
    elif scenario["runner"] == "covariance_features":
        # it scores a covariance, and makes no map
        assert "task" not in scenario
    else:
        task = task_of(scenario)
        assert (task.name == "forecast") == (scenario["card"] == "ocn.ssh.forecast")


@pytest.mark.parametrize(
    "path",
    sorted(METRICS.rglob("*.json")),
    ids=lambda p: p.relative_to(METRICS).as_posix(),
)
def test_committed_metrics_are_flat_and_as_expected(path):
    metrics = json.loads(path.read_text())
    assert all(isinstance(value, int | float) for value in metrics.values())
    # Every variant behaved as its scenario expects when these were written.
    assert metrics["as_expected"] == metrics["variants"]


@pytest.mark.parametrize("repository", ["geoknowledge", "geostack"])
def test_the_pinned_commit_is_the_submodule_commit(repository):
    pin_file = REPOSITORY / "configs" / "knowledge_base.yaml"
    pinned = yaml.safe_load(pin_file.read_text())
    # The commit the repository records for the submodule.
    listed = subprocess.run(
        ["git", "-C", str(REPOSITORY), "ls-tree", "HEAD", f"references/{repository}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert listed[2] == pinned[repository]["commit"]


def test_the_geostack_stage_runs_every_scenario_with_a_geostack_backend():
    path = REPOSITORY / "scripts" / "run_scenario.py"
    spec = importlib.util.spec_from_file_location("run_scenario", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    runners = {
        path.stem: yaml.safe_load(path.read_text())["runner"]
        for path in SCENARIOS.glob("*.yaml")
    }
    stages = yaml.safe_load((REPOSITORY / "dvc.yaml").read_text())["stages"]
    listed = set(stages["kb_geostack"]["foreach"])
    assert listed == {
        name for name, runner in runners.items() if runner in script.GEOSTACK
    }


def test_the_stack_sources_are_the_commits_the_pinned_geostack_holds():
    manifest = tomllib.loads((REPOSITORY / "pyproject.toml").read_text())
    overrides = manifest["tool"]["pixi"]["pypi-options"]["dependency-overrides"]
    # The submodules of the pinned geostack, by repository: their gitlinks at HEAD.
    held = {}
    for line in _git(
        GEOSTACK, "config", "-f", ".gitmodules", "--get-regexp", "url$"
    ).splitlines():
        key, url = line.split()
        path = _git(
            GEOSTACK, "config", "-f", ".gitmodules", key[: -len("url")] + "path"
        )
        held[url.removesuffix(".git")] = _git(
            GEOSTACK, "ls-tree", "HEAD", path.strip()
        ).split()[2]
    pinned = {name: spec for name, spec in overrides.items() if "rev" in spec}
    assert pinned
    for name, spec in pinned.items():
        assert spec["rev"] == held[spec["git"]], name


def _judged_on_parts():
    # the scenarios whose committed skill is also kept part by part, and their metrics
    for path in sorted(SCENARIOS.glob("*.yaml")):
        scenario = yaml.safe_load(path.read_text())
        metrics = json.loads((METRICS / f"{path.stem}.json").read_text())
        in_parts = any(".skill_split_" in name for name in metrics)
        if in_parts and "skill_above" in scenario["expected"]:
            yield pytest.param(scenario, metrics, id=path.stem)


@pytest.mark.parametrize("scenario, metrics", _judged_on_parts())
def test_a_committed_win_is_beyond_the_margin_its_scenario_states(scenario, metrics):
    spreads = scenario["expected"]["margin_spreads"]
    # The Spanish maps are the one exception, until their parts can be compared.
    assert (spreads is None) == (scenario["record"] == "spanish_network")
    for variant in scenario["variants"]:
        # a variant judged only on its front or its overshoot claims no win
        if spreads is None or {"judge_front", "judge_overshoot"} & set(variant):
            continue
        pattern = re.compile(re.escape(variant["id"]) + r"\.skill_split_\d+")
        gains = [value for name, value in metrics.items() if pattern.fullmatch(name)]
        if metrics[f"{variant['id']}.passed"]:
            assert np.mean(gains) > spreads * np.std(gains, ddof=1), variant["id"]
