"""How much of a drug, theophylline, is in the blood of twelve people over a day."""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import numpy as np


@dataclasses.dataclass(frozen=True)
class BloodLevels:
    """The blood samples of one person after one dose by mouth.

    Args:
        person: The number of the person in the record.
        dose: The drug swallowed, per kilogram of the person   [mg/kg].
        hours: When each sample was taken, after the dose   [h].
        levels: The drug in the blood plasma   [mg/L].
    """

    person: int
    dose: float
    hours: np.ndarray
    levels: np.ndarray


def read_blood_levels(path: str | Path) -> list[BloodLevels]:
    """Read ``theoph.csv``: columns Subject, Dose, Time and conc, a row per sample.

    Args:
        path: The file.

    Returns:
        The people, by their number.
    """
    rows: dict[int, list[tuple[float, float, float]]] = {}
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            values = (float(row["Time"]), float(row["conc"]), float(row["Dose"]))
            rows.setdefault(int(row["Subject"]), []).append(values)
    people = []
    for person in sorted(rows):
        hours, levels, doses = np.array(sorted(rows[person])).T
        people.append(BloodLevels(person, float(doses[0]), hours, levels))
    return people
