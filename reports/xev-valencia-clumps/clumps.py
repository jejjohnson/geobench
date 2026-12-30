"""The rain and the nights of València, and the extremal index θ of the days above a line in two ways: by runs, and from the gaps alone."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import estimate_extremal_index

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = ((1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
FILES = dict(
    rain=HERE.parent / "xev-valencia-wettest-day/data/noaa.csv",
    nights=HERE.parent / "xev-valencia-storms/data/nights.csv",
)


def read(name):
    """Every day of a record, mm or °C, NaN where NOAA has none."""
    first, last = CONFIG["years"]
    table = pd.read_csv(FILES[name], index_col="day", parse_dates=True).iloc[:, 0]
    return table.reindex(pd.date_range(f"{first}-01-01", f"{last}-12-31"))


def by_runs(above, r):
    """θ as the number of clusters over the number of days above the line, of one record or of each row of a table."""
    above = np.atleast_2d(above)
    days = xr.DataArray(above, dims=("record", "time"))
    found = estimate_extremal_index(days, 0.5, min_separation=r).values
    return found if len(found) > 1 else float(found[0])


def by_gaps(above):
    """θ from the days between one day above the line and the next, after Ferro and Segers (2003). Nobody has to say when a cluster is over."""
    gap = np.diff(np.flatnonzero(above)).astype(float)
    if gap.max() > 2:
        return min(
            1.0, 2 * (gap - 1).sum() ** 2 / (len(gap) * ((gap - 1) * (gap - 2)).sum())
        )
    return min(1.0, 2 * gap.sum() ** 2 / (len(gap) * (gap**2).sum()))


def every_way(above):
    """θ by runs with each r, and from the gaps."""
    return {f"runs {r}": by_runs(above, r) for r in CONFIG["quiet"]} | dict(
        gaps=by_gaps(above)
    )


def ranges(table, rng, times):
    """The range of θ when whole years are drawn again, so that a clump stays in one piece."""
    years = len(table)
    drawn = table[rng.integers(0, years, (times, years))].reshape(times, -1)
    ways = {f"runs {r}": by_runs(drawn, r) for r in CONFIG["quiet"]}
    ways["gaps"] = [by_gaps(row) for row in drawn]
    return {k: np.quantile(v, ENDS).tolist() for k, v in ways.items()}
