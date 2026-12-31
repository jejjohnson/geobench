"""Our scores of published maps beside the scores their authors published."""

from __future__ import annotations

import math
from collections.abc import Mapping


def compare_published(
    found: Mapping[str, float],
    published: Mapping[str, float],
    tolerances: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Whether our scores of a set of maps are the published ones.

    A score s with published value p agrees when |s − p| ≤ a, for an `absolute`
    tolerance a, or |s − p| ≤ r |p|, for a `relative` one r. One that is missing (NaN)
    does not agree.

    Args:
        found: Our scores, by name. Those that were not published are kept too.
        published: The published scores.
        tolerances: For each score, `{"absolute": a}` or `{"relative": r}`.

    Returns:
        Flat metrics: `<score>`, `<score>_published` and `<score>_within_tolerance`
        (1 or 0) for each, and `within_tolerance`, which is 1 when all of them agree.

    Raises:
        KeyError: If a published score was not computed or has no tolerance.

    Examples:
        >>> tolerances = {"mu": {"absolute": 0.01}, "wavelength": {"relative": 0.02}}
        >>> compare_published({"mu": 0.9}, {"mu": 0.92}, tolerances)["within_tolerance"]
        0.0
        >>> found, table = {"wavelength": 1.40}, {"wavelength": 1.42}
        >>> compare_published(found, table, tolerances)["within_tolerance"]
        1.0
    """
    metrics = {name: float(value) for name, value in found.items()}
    agree = []
    for name, value in published.items():
        tolerance = tolerances[name]
        allowed = tolerance.get("absolute", tolerance.get("relative", 0.0) * abs(value))
        # a table of two decimals: 0.93 and 0.92 are 0.01 apart, whatever the last bit
        close = math.isclose(found[name], value, rel_tol=0.0, abs_tol=allowed + 1e-12)
        agree.append(close)
        metrics[f"{name}_published"] = float(value)
        metrics[f"{name}_within_tolerance"] = float(close)
    metrics["within_tolerance"] = float(all(agree))
    return metrics
