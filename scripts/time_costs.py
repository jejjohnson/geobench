"""Time a batch of the knowledge base's strategies on this machine and write what each
cost at each size, with the machine's arithmetic rate.

The DVC stage ``kb_costs@<batch>`` runs this; ``pixi run costs <batch>`` runs it by
hand. The knowledge base reads the file to fit the constant of each cost it cites.
"""

from __future__ import annotations

from pathlib import Path

import cyclopts
import numpy as np
import yaml
from loguru import logger

from geobench.core import record, timing
from geobench.kb.backends.numpy.costs import CASES


REPOSITORY = Path(__file__).resolve().parent.parent
BATCHES = REPOSITORY / "configs" / "costs"
METRICS = REPOSITORY / "results" / "metrics" / "kb" / "costs"
PLOTS = REPOSITORY / "results" / "figures" / "kb" / "costs"
# The bytes of one number, as the knowledge base's platforms count them.
BYTES_PER_NUMBER = 8

app = cyclopts.App(help="Time a batch of strategies and write what each cost.")


def _measure(
    name: str, settings: dict, rate: float, seed: int, repeats: int
) -> timing.Timed:
    case = CASES[name]
    rng = np.random.default_rng(seed)
    # --- check the output at a small size ---
    inputs = case.inputs(settings["check"], rng)
    passed = case.check(inputs, case.run(**case.arguments(inputs)))
    # --- time it at each size ---
    measurements = []
    for sizes in settings["sizes"]:
        arguments = case.arguments(case.inputs(sizes, rng))
        held = sum(
            value.nbytes
            for value in arguments.values()
            if isinstance(value, np.ndarray)
        )

        def call(arguments: dict = arguments) -> object:
            return case.run(**arguments)

        seconds = timing.best_seconds(call, repeats)
        peak = timing.peak_bytes(call)
        measurements.append(
            {
                **{symbol: float(size) for symbol, size in sizes.items()},
                "seconds": seconds,
                "operations": seconds * rate,
                "numbers": (held + peak) / BYTES_PER_NUMBER,
            }
        )
        logger.info(f"{name} {sizes}: {seconds:.4g} s")
    return timing.Timed(name, passed, tuple(measurements))


@app.default
def main(batch: str) -> None:
    """Time every strategy of a batch and write its metrics and its rows.

    Args:
        batch: The name of a file in ``configs/costs/``, without ``.yaml``.
    """
    settings = yaml.safe_load((BATCHES / f"{batch}.yaml").read_text())
    rate = timing.arithmetic_rate(settings["rate"]["size"], settings["rate"]["repeats"])
    logger.info(f"arithmetic rate {rate:.3g} operations per second")
    timed = [
        _measure(name, strategy, rate, settings["seed"], settings["repeats"])
        for name, strategy in settings["strategies"].items()
    ]
    metrics = record.outcome_metrics(timed)
    metrics["platform.flops_per_second"] = rate
    metrics["platform.bytes_per_number"] = float(BYTES_PER_NUMBER)
    quantities = ("seconds", "operations", "numbers")
    rows = [
        {
            "strategy": item.variant,
            "sizes": " ".join(
                f"{name}={value:g}"
                for name, value in measurement.items()
                if name not in quantities
            ),
            **{name: measurement[name] for name in quantities},
        }
        for item in timed
        for measurement in item.measurements
    ]
    METRICS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    record.write_metrics(METRICS / f"{batch}.json", metrics)
    record.write_rows(PLOTS / f"{batch}.csv", rows)
    passed = int(metrics["as_expected"])
    logger.info(f"{batch}: {passed} of {len(timed)} strategies gave the right answer")


if __name__ == "__main__":
    app()
