"""Show that 70 stations have the month and the day of some readings swapped.

    python check_dates.py <geobench checkout>

Spanish network, daily highs. A reading dated 2 March is tested against the rest of Spain
on 2 March and on 3 February. Needs numpy and pandas.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

rows = pd.read_csv(
    Path(sys.argv[1]) / "data/raw/spanish_network/stations.csv",
    header=None,
    dtype=str,
    names=["station", "date", "element", "value", "m", "flag", "source", "time"],
)
rows = rows[rows.element == "TMAX"]
rows = rows.assign(
    date=pd.to_datetime(rows.date, format="%Y%m%d"), value=rows.value.astype(float) / 10
)
highs = rows.pivot(index="date", columns="station", values="value")


def swapped(day):
    return pd.Timestamp(day.year, day.day, day.month)


for year in range(2010, 2020):
    half = highs.loc[f"{year}-01-01" : f"{year}-06-30"]
    late = half[half.index.day > 12].notna().sum()
    suspect = [s for s in half if half[s].notna().any() and late[s] == 0]
    if not suspect:
        continue
    whole = [s for s in half if half[s].notna().sum() > 170]
    rest = highs[whole].mean(axis=1)
    scores, copies, readings = [], 0, 0
    for s in suspect:
        own = half[s].dropna()
        own = own[(own.index.day <= 12) & (own.index.day != own.index.month)]
        moved = pd.DatetimeIndex([swapped(d) for d in own.index])
        scores.append(
            [
                np.corrcoef(own, rest[own.index])[0, 1],
                np.corrcoef(own, rest[moved])[0, 1],
            ]
        )
        copies += int((highs[s].reindex(moved).to_numpy() == own.to_numpy()).sum())
        readings += len(own)
    as_dated, as_swapped = np.median(scores, axis=0)
    better = sum(b > a for a, b in scores)
    print(
        f"{year}: {len(suspect)} stations with no reading after day 12 | median correlation with the rest of Spain "
        f"{as_dated:.2f} as dated, {as_swapped:.2f} swapped (better at {better}) | {copies} of {readings} equal the reading on the swapped date"
    )
