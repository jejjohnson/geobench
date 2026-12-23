"""Whether a run fits a budget: the range its cost falls in, and the label it gets."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import yaml

from geobench.core import budget


REPOSITORY = Path(__file__).resolve().parents[1]
RUN_COSTS = REPOSITORY / "results" / "metrics" / "run_costs"
SCENARIOS = REPOSITORY / "configs" / "scenarios"
GIGABYTE = 1e9


def test_a_run_is_measured_with_the_memory_of_the_processes_it_starts(tmp_path):
    hold = "import time; held = bytearray(60_000_000); time.sleep(0.6)"
    child = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {hold!r}])"
    seconds, held = budget.run_cost([sys.executable, "-c", child], tmp_path)
    assert seconds > 0.6
    assert held > 60e6


def test_a_failed_run_has_no_cost(tmp_path):
    with pytest.raises(budget.RunError, match="code 3"):
        budget.run_cost([sys.executable, "-c", "raise SystemExit(3)"], tmp_path)


def test_the_same_machine_gives_the_timed_seconds_back():
    speed = {"python": 0.1, "matrices": 0.2}
    timed = budget.Range(4.0, 5.0)
    assert budget.scaled_seconds(timed, speed, speed, 4, 4, 1.0) == timed


def test_a_run_slows_between_the_least_and_the_most_slowed_job():
    timed, here = {"python": 1.0, "arrays": 1.0}, {"python": 3.0, "arrays": 0.5}
    found = budget.scaled_seconds(budget.Range(10.0, 10.0), timed, here, 4, 8, 1.0)
    # more cores than it was timed on are not counted on
    assert found == budget.Range(5.0, 30.0)


@pytest.mark.parametrize(
    ("seconds", "gigabytes", "label"),
    [
        ((10.0, 60.0), (0.2, 1.0), "run"),
        ((10.0, 61.0), (0.2, 1.0), "unsure"),
        ((10.0, 20.0), (0.2, 1.1), "unsure"),
        ((61.0, 90.0), (0.2, 0.3), "skip"),
        ((10.0, 20.0), (1.1, 1.2), "skip"),
        # never timed: only the least it can cost is known
        ((0.1, math.inf), (0.1, math.inf), "unsure"),
        ((61.0, math.inf), (0.1, math.inf), "skip"),
    ],
)
def test_only_a_run_over_budget_at_its_lowest_is_skipped(seconds, gigabytes, label):
    held = budget.Range(*(value * GIGABYTE for value in gigabytes))
    found = budget.verdict(budget.Range(*seconds), held, 60.0, GIGABYTE)
    assert found.label == label


def test_every_scenario_is_timed_in_the_environment_it_runs_in():
    stages = yaml.safe_load((REPOSITORY / "dvc.yaml").read_text())["stages"]
    timed = {
        scenario: item["environment"]
        for scenario, item in stages["run_costs"]["foreach"].items()
    }
    runs = {
        scenario: "libraries" if name.endswith("_libraries") else "default"
        for name, stage in stages.items()
        if name.startswith("kb_scenario")
        for scenario in stage["foreach"]
    }
    assert timed == runs


@pytest.fixture
def estimate(monkeypatch):
    monkeypatch.syspath_prepend(str(REPOSITORY / "scripts"))
    path = REPOSITORY / "scripts" / "estimate_benches.py"
    spec = importlib.util.spec_from_file_location("estimate_benches", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_every_scenario_was_timed_as_it_is_now(estimate):
    for path in SCENARIOS.glob("*.yaml"):
        timed = json.loads((RUN_COSTS / path.name).with_suffix(".json").read_text())
        assert timed["scenario_crc32"] == estimate.fingerprint(path.stem), path.stem


def test_a_scenario_never_timed_or_changed_since_is_unsure(
    estimate, monkeypatch, tmp_path
):
    monkeypatch.setattr(estimate, "RUN_COSTS", tmp_path)
    (tmp_path / "florida_current_gaps_v1.json").write_text('{"scenario_crc32": 0.0}')
    for scenario in ("florida_current_gaps_v1", "madrid_hot_years_v1"):
        seconds, held = estimate.cost_range(scenario, {}, {}, 4)
        assert budget.verdict(seconds, held, 1e-9, 1.0).label == "unsure"


def test_a_timed_scenario_brackets_what_it_took(estimate):
    scenario = "florida_current_gaps_v1"
    timed = json.loads((RUN_COSTS / f"{scenario}.json").read_text())
    speed = {job: timed[f"speed.{job}"] for job in ("python", "matrices", "arrays")}
    seconds, held = estimate.cost_range(scenario, {"margin": 1.2}, speed, 2)
    assert seconds.low == pytest.approx(timed["seconds.min"] / 1.2)
    # half the cores it was timed on: up to twice as slow, or half the processes
    assert seconds.high == pytest.approx(2.0 * timed["seconds.max"] * 1.2)
    assert held.low == pytest.approx(timed["bytes"] / 2.4)
    assert held.high == pytest.approx(timed["bytes"] * 1.2)


def test_a_timed_scenario_writes_nothing_into_the_results(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(REPOSITORY / "scripts")
    import run_scenario
    import time_scenario

    results = REPOSITORY / "results"

    def folders() -> dict[str, Path]:
        paths = vars(run_scenario).items()
        return {k: v for k, v in paths if isinstance(v, Path) and results in v.parents}

    seen = []
    for name, path in folders().items():
        # so that the folders come back after the test
        monkeypatch.setattr(run_scenario, name, path)
    monkeypatch.setattr(run_scenario, "run", lambda scenario: seen.append(folders()))
    time_scenario.once("any", tmp_path)
    assert seen == [{}]
