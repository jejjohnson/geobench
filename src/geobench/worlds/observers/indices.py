"""The monthly climate indices, as NOAA writes them: a line a year."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from jaxtyping import Float, Int


MONTHS = 12


@dataclasses.dataclass(frozen=True)
class MonthlyIndices:
    """Several indices over the same months, one after the other.

    Args:
        years: The year of each month.
        months: Its month, 1 to 12.
        values: Each index by its name, in its own units.
    """

    years: Int[np.ndarray, " time"]
    months: Int[np.ndarray, " time"]
    values: Mapping[str, Float[np.ndarray, " time"]]

    def table(self, names: Sequence[str]) -> Float[np.ndarray, "time index"]:
        """The named indices, one column each."""
        return np.stack([self.values[name] for name in names], axis=1)


def _year(line: str) -> int | None:
    # a year and its twelve values; the header, the sign for no value and the notes
    # around them are none
    words = line.split()
    return int(words[0]) if len(words) == 1 + MONTHS and words[0].isdigit() else None


def kept_years(content: bytes, first: int, last: int) -> bytes:
    """The years of an index file a record is pinned on, as they were written.

    NOAA writes the file again each month, so only years that are over can be pinned.

    Examples:
        >>> rows = b"1950 1951\\n" + b"1950" + b" 1.0" * 12 + b"\\n1951" + b" 2.0" * 12
        >>> kept_years(rows, 1950, 1950).split()[:3]
        [b'1950', b'1.0', b'1.0']
    """
    kept = []
    for line in content.decode().splitlines(keepends=True):
        year = _year(line)
        if year is not None and first <= year <= last:
            kept.append(line)
    return "".join(kept).encode()


def read_index(path: str | Path) -> dict[tuple[int, int], float]:
    """An index file of ``kept_years``: the value of each year and month."""
    values = {}
    for line in Path(path).read_text().splitlines():
        year, *months = line.split()
        for month, value in enumerate(months, start=1):
            values[int(year), month] = float(value)
    return values


def read_global_months(path: str | Path) -> dict[tuple[int, int], float]:
    """NOAAGlobalTemp's monthly file: the year, the month and the anomaly   [°C]."""
    rows = [line.split() for line in Path(path).read_text().splitlines()]
    return {(int(row[0]), int(row[1])): float(row[2]) for row in rows}


def read_indices(folder: str | Path) -> MonthlyIndices:
    """Every index of a record's folder, over the months that all of them have.

    Args:
        folder: The ``.data`` files of ``kept_years``, each named after its index, and
            ``global_temperature.asc``.

    Raises:
        ValueError: If a month is missing between the first and the last, or holds a
            sign for no value.
    """
    folder = Path(folder)
    read = {path.stem: read_index(path) for path in sorted(folder.glob("*.data"))}
    name = "global_temperature"
    read[name] = read_global_months(folder / f"{name}.asc")
    shared = sorted(set.intersection(*(set(values) for values in read.values())))
    years, months = np.array(shared).T
    if np.any(np.diff(MONTHS * years + months) != 1):
        raise ValueError(f"{folder} has a month missing")
    table = {key: np.array([of[at] for at in shared]) for key, of in read.items()}
    # the archives' signs for no value are -99.9 and below
    if any(np.any(values < -90.0) for values in table.values()):
        raise ValueError(f"{folder} has a month with no value")
    return MonthlyIndices(years, months, table)
