"""The bench's results: what a run writes, and the files the pipeline committed."""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import json
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

from geobench.core import record


REPOSITORY = Path(__file__).resolve().parents[2]
SCENARIOS = REPOSITORY / "configs" / "scenarios"
METRICS = REPOSITORY / "results" / "metrics" / "kb"
GEOSTACK = REPOSITORY / "references" / "geostack"

# The cards a scenario may be scored for: those geoknowledge's application pages name
# (applications/sources.md, ocean_surface.md, land_extremes.md, sensor_fusion.md,
# calibration.md) and the four MethaneBench adds (applications/methanebench.md). A card
# outside this list is a typo or a card the catalogue has not caught up with yet.
CARDS = {
    "atm.met.wind", "atm.met.stability", "atm.turb.dispersion",
    "atm.rtm.forward", "atm.rtm.emulate", "atm.disp.emulate",
    "atm.ch4.retrieve", "atm.ch4.detect", "atm.ch4.grid", "atm.ch4.emission",
    "atm.ch4.attribute", "atm.ch4.persistency", "atm.ch4.inventory",
    "atm.ch4.map", "atm.ch4.flux",
    "ocn.ssh.map", "ocn.ssh.forecast", "ocn.ssh.derive",
    "ocn.sst.map", "ocn.sst.forecast", "ocn.sst.derive",
    "ocn.sss.map", "ocn.oc.map", "ocn.oc.derive", "ocn.qg.emulate",
    "obs.fusion.spatial", "obs.fusion.temporal", "obs.fusion.spectral",
    "obs.fusion.spatiospectral", "obs.fusion.support",
    "lnd.tx.extremes", "lnd.tx.derive", "lnd.precip.pot",
    "cal.lgss", "cal.l63", "cal.l96",
}  # fmt: skip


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
    # A card id (domain, subject, task: atm.ch4.emission) from the catalogue.
    assert scenario["card"] in CARDS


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
