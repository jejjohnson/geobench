"""Command line: ``python -m kbbench run``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import cyclopts
from geokb._src import entries
from loguru import logger

from kbbench._src import detection, loading, mapping, methane


app = cyclopts.App(help="Run the knowledge base's selected plans against known truth.")
RUNNERS = {
    "detection": detection.run_scenario,
    "methane": methane.run_scenario,
    "mapping": mapping.run_scenario,
}


def _geostack_argument(runner: str) -> object | None:
    """What a runner takes to run its steps with the linked GeoStack code."""
    if runner == "methane":
        from kbbench._src.methane_geostack import GEOSTACK_STEPS

        return GEOSTACK_STEPS
    if runner == "mapping":
        from kbbench._src.mapping_geostack import local_optimal_interpolation

        return local_optimal_interpolation
    return None


@app.command
def run(
    scenario: str | None = None,
    root: Path | None = None,
    backend: Literal["numpy", "geostack"] = "numpy",
) -> None:
    """Run every variant of a scenario and compare with what it expects.

    Without a scenario, every scenario is run. ``root`` is the ``knowledge/kb``
    folder of a geostack checkout (default: ``$GEOKB_ROOT``). With
    ``--backend geostack`` the steps that are linked to GeoStack code are run by
    that code (needs the ``geostack`` extra); scenarios without such steps are
    skipped.
    """
    knowledge_base = loading.load(root)
    scenarios = entries.by_part(knowledge_base, "scenario")
    chosen = [entry for entry in scenarios if scenario in (None, entry["id"])]
    surprises = 0
    for entry in chosen:
        arguments = [knowledge_base, entry]
        if backend == "geostack":
            swapped = _geostack_argument(entry["runner"])
            if swapped is None:
                logger.info(f"scenario {entry['id']}: no geostack steps, skipped")
                continue
            arguments.append(swapped)
        logger.info(f"scenario {entry['id']} ({backend})")
        for outcome in RUNNERS[entry["runner"]](*arguments):
            result = "pass" if outcome.passed else "fail"
            note = "" if outcome.as_expected else "  ← not as expected"
            verdict = f"{result} (expected {outcome.expect})"
            logger.info(f"  {outcome.variant}: {verdict}; {outcome.summary}{note}")
            surprises += not outcome.as_expected
    if surprises:
        sys.exit(1)


if __name__ == "__main__":
    app()
