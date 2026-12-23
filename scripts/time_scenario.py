"""Time one scenario of the bench as a user runs it, start-up included, with the most
memory it held and the speed of the machine.

The DVC stage ``run_costs@<scenario>`` runs this, on a machine that does nothing else;
``scripts/estimate_benches.py`` reads the files to say which benches fit a budget.
"""

from __future__ import annotations

import sys
import tempfile
import zlib
from pathlib import Path

import cyclopts
import psutil
import yaml
from loguru import logger

from geobench.core import budget, record


REPOSITORY = Path(__file__).resolve().parent.parent
SCENARIOS = REPOSITORY / "configs" / "scenarios"
SETTINGS = REPOSITORY / "configs" / "budget.yaml"
# Beside `kb/`, not in it: geoknowledge copies every file under `kb/` as evidence.
RUN_COSTS = REPOSITORY / "results" / "metrics" / "run_costs"

app = cyclopts.App(help="Time one scenario of the bench and write what it cost.")


def fingerprint(scenario: str) -> float:
    """A number that changes with the scenario's file, since metrics are numbers."""
    return float(zlib.crc32((SCENARIOS / f"{scenario}.yaml").read_bytes()))


def usable_cores() -> int:
    """The cores this process may use, which can be fewer than the machine has."""
    process = psutil.Process()
    # macOS has no affinity to ask for
    if hasattr(process, "cpu_affinity"):
        return len(process.cpu_affinity())
    return psutil.cpu_count() or 1


@app.command
def once(scenario: str, folder: Path) -> None:
    """Run a scenario and write its results in another folder than the pipeline's."""
    import run_scenario

    run_scenario.METRICS = folder / "metrics"
    run_scenario.PLOTS = folder / "figures"
    run_scenario.PREDICTIONS = folder / "predictions"
    run_scenario.run(scenario)


@app.default
def main(scenario: str) -> None:
    """Time a scenario and write ``results/metrics/run_costs/<scenario>.json``.

    Args:
        scenario: The scenario's id, the name of its file in ``configs/scenarios``.
    """
    settings = yaml.safe_load(SETTINGS.read_text())
    costs, speeds = [], []
    for _ in range(settings["repeats"]):
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, __file__, "once", scenario, folder]
            speeds.append(budget.machine_speed(**settings["speed_test"]))
            costs.append(budget.run_cost(command, REPOSITORY))
    seconds, held = zip(*costs, strict=True)
    metrics = {
        "seconds.min": min(seconds),
        "seconds.max": max(seconds),
        "bytes": max(held),
        "cores": float(usable_cores()),
        "scenario_crc32": fingerprint(scenario),
        **{f"speed.{job}": min(speed[job] for speed in speeds) for job in speeds[0]},
    }
    record.write_metrics(RUN_COSTS / f"{scenario}.json", metrics)
    logger.info(f"{scenario}: {max(seconds):.1f} s, {max(held) / 1e6:.0f} MB")


if __name__ == "__main__":
    app()
