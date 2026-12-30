"""The wettest and the hottest day of each year at AEMET's long stations in Iberia. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-two-climates && env PYTHONPATH=../../src:../xev-iberia-drivers uv run python fetch_stations.py

AEMET's table is in the project's storage, so the AZURE_STORAGE_* variables have to be set (`.env.example`).
"""

import io

import numpy as np
import pandas as pd
from climates import HERE
from maps import cells

from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


CONFIG = read_settings(__file__)
COLUMNS = dict(rain="precipitation_max", heat="temperature_max")


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    table = pd.read_parquet(io.BytesIO(read_stored(CONFIG["aemet"])))
    first, last = CONFIG["years"]
    table = table[table.year.between(first, last)]
    lat, lon = cells()
    where = table.groupby("station_id")[["name", "lat", "lon", "altitude"]].first()
    away = np.hypot(
        lat[None] - where.lat.to_numpy()[:, None],
        lon[None] - where.lon.to_numpy()[:, None],
    )
    where["cell"] = away.argmin(1)
    where = where[away.min(1) <= CONFIG["nearest"]]
    rows = []
    for kind, column in COLUMNS.items():
        months = table[table.station_id.isin(where.index)].pivot_table(
            index=["station_id", "year"], columns="month", values=column
        )
        whole = months[list(CONFIG["months"][kind])].notna().all(axis=1)
        tops = months.max(axis=1)[whole].rename("top").reset_index()
        years = tops.groupby("station_id").year.transform("size")
        rows.append(tops[years >= CONFIG["whole"]].assign(kind=kind))
    tops = pd.concat(rows)[["kind", "station_id", "year", "top"]]
    tops.to_csv(HERE / "data/tops.csv", index=False)
    where[where.index.isin(tops.station_id)].to_csv(HERE / "data/stations.csv")
    print(tops.groupby("kind").station_id.nunique(), len(tops))
