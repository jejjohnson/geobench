"""The influenza cases that German laboratories confirm, week by week in each state."""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import numpy as np


# The names of the Robert Koch Institute's columns, and of its rows for all ages.
_EVERY_AGE = "00+"
_WHOLE_COUNTRY = "Deutschland"


@dataclasses.dataclass(frozen=True)
class WeeklyCases:
    """The confirmed cases of one state.

    Args:
        weeks: The year and the week (ISO 8601) in which an office heard of the case.
        cases: How many, for each week.
        people: How many live in the state, from the cases and their share.
    """

    weeks: tuple[tuple[int, int], ...]
    cases: np.ndarray
    people: float

    def winter(self, year: int, first: int, last: int) -> np.ndarray:
        """The cases from week ``first`` of a year to week ``last`` of the next."""
        inside = [(year, first) <= week <= (year + 1, last) for week in self.weeks]
        return self.cases[np.array(inside)]


def read_weekly_cases(path: str | Path) -> dict[str, WeeklyCases]:
    """Read ``IfSG_Influenzafaelle.tsv``, for all ages together.

    A week without a row for a state had no case there, so it counts as zero.

    Args:
        path: The file.

    Returns:
        The states by their German name, without the row for the whole country.
    """
    counts: dict[str, dict[tuple[int, int], tuple[int, float]]] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row["Altersgruppe"] != _EVERY_AGE:
                continue
            year, week = row["Meldewoche"].split("-W")
            found = (int(row["Fallzahl"]), float(row["Inzidenz"]))
            counts.setdefault(row["Region"], {})[int(year), int(week)] = found
    weeks = tuple(sorted(counts.pop(_WHOLE_COUNTRY)))
    states = {}
    for name, found in counts.items():
        # the week with most cases, where rounding the share matters least
        cases, share = max(found.values())
        states[name] = WeeklyCases(
            weeks=weeks,
            cases=np.array([found.get(week, (0, 0.0))[0] for week in weeks], float),
            people=1e5 * cases / share,
        )
    return states
