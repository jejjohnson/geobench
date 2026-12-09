"""The metrics of one run of a bench: flat scalars, keyed by variant and quantity."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Protocol


class Scored(Protocol):
    """What a runner's outcome of one variant gives the record."""

    variant: str
    passed: bool

    @property
    def as_expected(self) -> bool: ...

    def scores(self) -> dict[str, float]: ...


def outcome_metrics(outcomes: Iterable[Scored]) -> dict[str, float]:
    """The metrics of every variant, as ``<variant>.<quantity>`` keys.

    Each variant gives ``passed`` and ``as_expected`` as 1 or 0, then its own
    scores. Two counts close the record: ``variants`` and ``as_expected``, so
    one number says whether the run behaved as its scenario expects.

    Args:
        outcomes: The outcomes of one run, one per variant.

    Returns:
        A flat dict of scalars, as a DVC metrics file holds.

    Examples:
        >>> import dataclasses
        >>> @dataclasses.dataclass
        ... class Toy:
        ...     variant: str
        ...     passed: bool
        ...     as_expected: bool
        ...     def scores(self):
        ...         return {"error": 0.25}
        >>> metrics = outcome_metrics([Toy("baseline", True, True)])
        >>> metrics["baseline.error"], metrics["variants"], metrics["as_expected"]
        (0.25, 1.0, 1.0)
        >>> outcome_metrics([])
        {'variants': 0.0, 'as_expected': 0.0}
    """
    metrics: dict[str, float] = {}
    count = 0
    expected = 0
    for outcome in outcomes:
        metrics[f"{outcome.variant}.passed"] = float(outcome.passed)
        metrics[f"{outcome.variant}.as_expected"] = float(outcome.as_expected)
        for name, value in outcome.scores().items():
            metrics[f"{outcome.variant}.{name}"] = float(value)
        count += 1
        expected += int(outcome.as_expected)
    metrics["variants"] = float(count)
    metrics["as_expected"] = float(expected)
    return metrics


def summary_metrics(prefix: str, values: Sequence[float]) -> dict[str, float]:
    """The smallest, largest and mean of repeated measurements of one quantity.

    x̄ = (1 / n) ∑ᵢ xᵢ

    Args:
        prefix: Key of the quantity, such as ``measure.ime_flux.relative_error``.
        values: The n measurements, one per seed.

    Returns:
        ``<prefix>.min``, ``.max``, ``.mean`` and ``.count``.

    Raises:
        ValueError: If ``values`` is empty.

    Examples:
        >>> summary = summary_metrics("error", [-0.2, -0.1])
        >>> summary["error.min"], summary["error.max"], summary["error.count"]
        (-0.2, -0.1, 2.0)
    """
    if not values:
        raise ValueError(f"no measurements of {prefix}")
    return {
        f"{prefix}.min": float(min(values)),
        f"{prefix}.max": float(max(values)),
        f"{prefix}.mean": float(sum(values) / len(values)),
        f"{prefix}.count": float(len(values)),
    }


def write_metrics(path: str | Path, metrics: Mapping[str, float]) -> None:
    """Write a metrics file: one JSON object of scalars, keys in a stable order.

    Args:
        path: The file the DVC stage declares under ``metrics``.
        metrics: Flat scalars.

    Raises:
        TypeError: If a value is not a number.
    """
    for key, value in metrics.items():
        if not isinstance(value, int | float):
            raise TypeError(f"{key} is {type(value).__name__}, not a number")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(metrics), indent=2) + "\n")


def write_rows(path: str | Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write the per-draw values of a run as CSV, the plots of its DVC stage.

    Args:
        path: The file the DVC stage declares under ``plots``.
        rows: One dict per draw; every row has the keys of the first.

    Raises:
        ValueError: If ``rows`` is empty.
    """
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
