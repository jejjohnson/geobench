"""Run one scenario of the bench and write its metrics and its per-draw values.

The DVC stage ``kb_scenario@<scenario>`` runs this; ``pixi run bench <scenario>``
runs it by hand.
"""

from __future__ import annotations

from pathlib import Path

import cyclopts
from loguru import logger

from geobench.core import record
from geobench.experiment import knowledge
from geobench.experiment.runners import mapping, methane_flux, plume_detection


REPOSITORY = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE = REPOSITORY / "references" / "geostack" / "knowledge" / "kb"
SCENARIOS = REPOSITORY / "configs" / "scenarios"
METRICS = REPOSITORY / "results" / "metrics" / "kb"
PLOTS = REPOSITORY / "results" / "figures" / "kb"

app = cyclopts.App(help="Run one scenario of the bench and write its results.")


def _measure_methane(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    measure = scenario["measure"]
    metrics: dict[str, float] = {}
    rows: list[dict] = []
    for strategy in measure["strategies"]:
        errors = methane_flux.measure_baseline(
            knowledge_base, scenario, strategy, seeds=measure["seeds"]
        )
        prefix = f"measure.{strategy}.relative_error"
        metrics |= record.summary_metrics(prefix, errors)
        rows += [
            {"strategy": strategy, "seed": seed, "relative_error": error}
            for seed, error in enumerate(errors)
        ]
    return metrics, rows


def _measure_detection(knowledge_base: dict, scenario: dict) -> tuple[dict, list]:
    measure = scenario["measure"]
    rates = [float(rate) for rate in measure["source_rates_kg_per_h"]]
    metrics: dict[str, float] = {}
    rows: list[dict] = []
    for strategy in measure["strategies"]:
        found = plume_detection.detection_curve(
            knowledge_base, scenario, strategy, rates, scenes=measure["scenes"]
        )
        for rate, share in zip(rates, found, strict=True):
            metrics[f"measure.{strategy}.detection_rate.{rate:g}"] = share
            rows.append(
                {"strategy": strategy, "source_rate_kg_per_h": rate, "rate": share}
            )
        metrics[f"measure.{strategy}.scenes"] = float(measure["scenes"])
        # False alarms: the same test on scenes with no source at all.
        empty = measure["false_alarm_scenes"]
        (false_alarm_rate,) = plume_detection.detection_curve(
            knowledge_base, scenario, strategy, [0.0], scenes=empty
        )
        metrics[f"measure.{strategy}.false_alarm_rate"] = false_alarm_rate
        metrics[f"measure.{strategy}.false_alarm_scenes"] = float(empty)
    return metrics, rows


RUNNERS = {
    "methane": methane_flux.run_scenario,
    "detection": plume_detection.run_scenario,
    "mapping": mapping.run_scenario,
}
MEASURES = {"methane": _measure_methane, "detection": _measure_detection}


@app.default
def run(scenario: str) -> None:
    """Run every variant of a scenario, and its measurements if it asks for any.

    Writes ``results/metrics/kb/<scenario>.json`` and
    ``results/figures/kb/<scenario>.csv``.

    Args:
        scenario: The scenario's id, the name of its file in ``configs/scenarios``.
    """
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    entry = knowledge_base[scenario]
    outcomes = RUNNERS[entry["runner"]](knowledge_base, entry)
    for outcome in outcomes:
        note = "" if outcome.as_expected else "  (not as expected)"
        logger.info(f"{outcome.variant}: {outcome.summary}{note}")
    metrics = record.outcome_metrics(outcomes)
    rows = [{"variant": outcome.variant, **outcome.scores()} for outcome in outcomes]
    if "measure" in entry:
        measured, rows = MEASURES[entry["runner"]](knowledge_base, entry)
        metrics |= measured
    record.write_metrics(METRICS / f"{scenario}.json", metrics)
    record.write_rows(PLOTS / f"{scenario}.csv", rows)
    expected = int(metrics["as_expected"])
    logger.info(f"{scenario}: {expected} of {len(outcomes)} variants as expected")


if __name__ == "__main__":
    app()
