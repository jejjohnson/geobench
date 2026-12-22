"""Say which benches fit a budget of time and memory on this machine. It only advises:
nothing is run and nothing is skipped.

``pixi run budget --seconds 60`` runs this. A scenario that was timed (the DVC stage
``run_costs@<scenario>``) is scaled by how fast this machine is beside the one that
timed it. One that was not is ``unsure``: the knowledge base's formulas are for the
sizes its sentence asks about, and a scenario runs smaller ones.
"""

from __future__ import annotations

import json
import math

import cyclopts
import psutil
import yaml
from loguru import logger
from time_scenario import RUN_COSTS, SCENARIOS, SETTINGS, fingerprint, usable_cores

from geobench.core import budget


app = cyclopts.App(help="Say which benches fit a budget of time and memory.")


def cost_range(
    scenario: str, settings: dict, speed: dict, cores: float
) -> tuple[budget.Range, budget.Range]:
    """The seconds and the bytes a scenario may take on this machine."""
    path = RUN_COSTS / f"{scenario}.json"
    timed = json.loads(path.read_text()) if path.exists() else {}
    if timed.get("scenario_crc32") != fingerprint(scenario):
        return budget.Range(0.0, math.inf), budget.Range(0.0, math.inf)
    timed_speed = {job: timed[f"speed.{job}"] for job in speed}
    seconds = budget.scaled_seconds(
        budget.Range(timed["seconds.min"], timed["seconds.max"]),
        timed_speed,
        speed,
        timed["cores"],
        cores,
        settings["margin"],
    )
    held = budget.scaled_bytes(
        timed["bytes"], timed["cores"], cores, settings["margin"]
    )
    return seconds, held


def _span(low: float, high: float) -> str:
    return f"{low:.3g} to {high:.3g}" if math.isfinite(high) else "unknown"


@app.default
def main(
    seconds: float = 60.0, memory_gb: float | None = None, cores: int | None = None
) -> None:
    """Label every scenario ``run``, ``unsure`` or ``skip``, with the reason.

    Args:
        seconds: The time one bench may take.
        memory_gb: The memory it may hold; what this machine has free when not given.
        cores: The cores it may use; those of this machine when not given.
    """
    settings = yaml.safe_load(SETTINGS.read_text())
    memory = memory_gb * 1e9 if memory_gb else float(psutil.virtual_memory().available)
    cores = cores or usable_cores()
    speed = budget.machine_speed(**settings["speed_test"])
    rows = []
    for path in SCENARIOS.glob("*.yaml"):
        taken, held = cost_range(path.stem, settings, speed, cores)
        found = budget.verdict(taken, held, seconds, memory)
        rows.append((taken.low, path.stem, taken, held, found))
    logger.info(
        f"budget: {seconds:g} s and {memory / 1e9:.3g} GB a bench, {cores} cores"
    )
    for _, name, taken, held, found in sorted(rows, key=lambda row: row[:2]):
        logger.info(
            f"{found.label:6} {name:38} {_span(taken.low, taken.high):>16} s  "
            f"{_span(held.low / 1e9, held.high / 1e9):>16} GB  {found.reason}"
        )


if __name__ == "__main__":
    app()
