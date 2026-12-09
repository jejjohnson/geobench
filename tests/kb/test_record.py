"""The bench's results: what a run writes, and the files the pipeline committed."""

from __future__ import annotations

import csv
import dataclasses
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from geobench.core import record


REPOSITORY = Path(__file__).resolve().parents[2]
SCENARIOS = REPOSITORY / "configs" / "scenarios"
METRICS = REPOSITORY / "results" / "metrics" / "kb"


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
    listed = set(stages["kb_scenario"]["foreach"])
    assert listed == {path.stem for path in SCENARIOS.glob("*.yaml")}


@pytest.mark.parametrize("path", sorted(METRICS.glob("*.json")), ids=lambda p: p.stem)
def test_committed_metrics_are_flat_and_as_expected(path):
    metrics = json.loads(path.read_text())
    assert all(isinstance(value, int | float) for value in metrics.values())
    # Every variant behaved as its scenario expects when these were written.
    assert metrics["as_expected"] == metrics["variants"]


def test_the_pinned_commit_is_the_submodule_commit():
    pin_file = REPOSITORY / "configs" / "knowledge_base.yaml"
    pinned = yaml.safe_load(pin_file.read_text())
    # The commit the repository records for the submodule.
    listed = subprocess.run(
        ["git", "-C", str(REPOSITORY), "ls-tree", "HEAD", "references/geostack"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert listed[2] == pinned["geostack"]["commit"]
