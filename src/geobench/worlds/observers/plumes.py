"""The methane plumes seen from aircraft, one row a plume, as Excel files publish them."""

from __future__ import annotations

import csv
import dataclasses
import io
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float

from geobench.worlds.observers.station import flat_map


@dataclasses.dataclass(frozen=True)
class PlumeTable:
    """Plumes in the order they were seen.

    Args:
        sources: The name the authors gave the source of each plume.
        aircraft: The instrument that saw it, ``ang`` or ``GAO``.
        days: The day it was seen.
        latitudes: Where it starts   [degree].
        longitudes: Where it starts   [degree].
        rates: Its emission rate   [kg/h].
    """

    sources: np.ndarray
    aircraft: np.ndarray
    days: np.ndarray
    latitudes: Float[np.ndarray, " plume"]
    longitudes: Float[np.ndarray, " plume"]
    rates: Float[np.ndarray, " plume"]

    def where(self, kept: Bool[np.ndarray, " plume"]) -> PlumeTable:
        """The plumes marked, in the same order."""
        columns = dataclasses.asdict(self)
        return PlumeTable(**{name: of[kept] for name, of in columns.items()})

    def positions(self, centre_latitude: float) -> Float[np.ndarray, "plume coord"]:
        """East and north on a flat map with true distances along one parallel   [m]."""
        return 1e3 * flat_map(self.latitudes, self.longitudes, centre_latitude)

    def first_seen(self) -> PlumeTable:
        """The first plume of each source, so that each source counts once."""
        _, first = np.unique(self.sources, return_index=True)
        return self.where(np.isin(np.arange(self.sources.size), first))


def kept_sheet(
    content: bytes,
    sheet: str,
    columns: Sequence[str],
    box: Mapping[str, Sequence[float]],
) -> bytes:
    """The rows of an Excel sheet a record is pinned on, as comma-separated text.

    Needs xlrd, which only the pixi environment ``records`` has.

    Args:
        content: The Excel file (.xls).
        sheet: The name of the sheet, whose first row names the columns.
        columns: The columns to keep, in this order.
        box: For some of them, the lowest and the highest value of a row to keep.
    """
    import xlrd

    book = xlrd.open_workbook(file_contents=content)
    header, *rows = book.sheet_by_name(sheet).get_rows()
    names = [cell.value for cell in header]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for cells in rows:
        row = dict(zip(names, cells, strict=True))
        if any(not low <= row[n].value <= high for n, (low, high) in box.items()):
            continue
        writer.writerow(
            xlrd.xldate_as_datetime(row[name].value, book.datemode).date()
            if row[name].ctype == xlrd.XL_CELL_DATE
            else row[name].value
            for name in columns
        )
    return out.getvalue().encode()


def read_plumes(path: str | Path) -> PlumeTable:
    """A plume table of ``kept_sheet``, put in the order the plumes were seen.

    The name of a plume holds the aircraft and the second it was seen, as in
    ``ang20190922t192642-2``.
    """
    with Path(path).open(newline="") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: (row["candidate_id"][3:18], row["candidate_id"]))

    def numbers(name: str) -> Float[np.ndarray, " plume"]:
        return np.array([float(row[name]) for row in rows])

    return PlumeTable(
        sources=np.array([row["source_id"] for row in rows]),
        aircraft=np.array([row["candidate_id"][:3] for row in rows]),
        days=np.array([row["date"] for row in rows], dtype="datetime64[D]"),
        latitudes=numbers("plume_lat"),
        longitudes=numbers("plume_lon"),
        rates=numbers("qplume"),
    )
