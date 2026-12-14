"""Time a batch of the knowledge base's strategies on this machine, in rounds, and write
what each cost at each size, with the machine's arithmetic rate measured beside it.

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
from geobench.kb.backends.libraries import costs as library_costs
from geobench.kb.backends.numpy import costs as numpy_costs


# The NumPy cases run in every environment, the library cases in `libraries`.
CASES = {**numpy_costs.CASES, **library_costs.LIBRARY_CASES}


REPOSITORY = Path(__file__).resolve().parent.parent
BATCHES = REPOSITORY / "configs" / "costs"
METRICS = REPOSITORY / "results" / "metrics" / "kb" / "costs"
PLOTS = REPOSITORY / "results" / "figures" / "kb" / "costs"
# The bytes of one number, as the knowledge base's platforms count them.
BYTES_PER_NUMBER = 8

app = cyclopts.App(help="Time a batch of strategies and write what each cost.")


def _measure(
    name: str, settings: dict, batch: dict, *, memory: bool
) -> tuple[bool, list[dict[str, float]]]:
    """One round: check a strategy, then time it at each size beside the machine's rate.

    The inputs come from the batch's seed, so every round times the same inputs.
    """
    case = CASES[name]
    rng = np.random.default_rng(batch["seed"])
    # --- check the output at a small size ---
    inputs = case.inputs(settings["check"], rng)
    passed = case.check(inputs, case.run(**case.arguments(inputs)))
    # --- time it at each size ---
    measurements = []
    for sizes in settings["sizes"]:
        arguments = case.arguments(case.inputs(sizes, rng))

        def call(arguments: dict = arguments) -> object:
            return case.run(**arguments)

        # the rate just before the call, so a change of the machine's speed during
        # the batch is in both
        rate = timing.arithmetic_rate(batch["rate"]["size"], batch["rate"]["repeats"])
        seconds = timing.best_seconds(call, batch["repeats"])
        measurement = {
            **{symbol: float(size) for symbol, size in sizes.items()},
            "seconds": seconds,
            "rate": rate,
            "operations": seconds * rate,
        }
        if memory:
            held = timing.held_bytes(arguments)
            measurement["numbers"] = (held + timing.peak_bytes(call)) / BYTES_PER_NUMBER
        measurements.append(measurement)
        logger.info(f"{name} {sizes}: {seconds:.4g} s at {rate:.3g} per second")
    return passed, measurements


@app.default
def main(batch: str) -> None:
    """Time every strategy of a batch in rounds, and write its metrics and its rows.

    Each round times every strategy at every size, so the rounds are minutes apart
    and a change of the machine's speed shows as a difference between them. Memory is
    measured in the first round only: it is a count, the same in every round. A
    strategy marked ``memory: false`` has none measured, for an allocator
    ``tracemalloc`` cannot see (JAX's).

    Args:
        batch: The name of a file in ``configs/costs/``, without ``.yaml``.
    """
    settings = yaml.safe_load((BATCHES / f"{batch}.yaml").read_text())
    strategies = settings["strategies"]
    rounds = {name: [] for name in strategies}
    for number in range(settings["rounds"]):
        logger.info(f"{batch}: round {number + 1} of {settings['rounds']}")
        for name, strategy in strategies.items():
            counted = number == 0 and strategy.get("memory", True)
            measured = _measure(name, strategy, settings, memory=counted)
            rounds[name].append(measured)
    timed = [timing.combine_rounds(name, rounds[name]) for name in strategies]
    rates = [
        one["rate"]
        for found in rounds.values()
        for _, measurements in found
        for one in measurements
    ]
    metrics = record.outcome_metrics(timed)
    metrics["platform.flops_per_second"] = float(np.median(rates))
    metrics["platform.bytes_per_number"] = float(BYTES_PER_NUMBER)
    metrics["rounds"] = float(settings["rounds"])
    quantities = ("seconds", "operations", "numbers")
    rows = [
        {
            "strategy": item.variant,
            "sizes": " ".join(
                f"{name}={value:g}"
                for name, value in measurement.items()
                if name not in quantities and "." not in name
            ),
            # a strategy whose memory is not measured leaves its cell empty
            **{name: measurement.get(name, "") for name in quantities},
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
