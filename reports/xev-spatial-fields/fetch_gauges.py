"""The gauges of AEMET that chapter 12 left out, since their records are short or too close to a longer one. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-spatial-fields && env PYTHONPATH=../../src:../xev-iberia-stations uv run python fetch_gauges.py

AEMET's table is in the project's storage, so the AZURE_STORAGE_* variables have to be set (`.env.example`).
"""

import io

import numpy as np
import pandas as pd
from fields import HERE
from network import apart, stations

from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    table = pd.read_parquet(io.BytesIO(read_stored(CONFIG["aemet"])))
    table = table[table.year.between(*CONFIG["years"]) & (table.lat > CONFIG["south"])]
    months = table.pivot_table(
        index=["station_id", "year"],
        columns="month",
        values="precipitation_max",
        aggfunc="max",
    )
    tops = months.max(axis=1)[months.notna().all(axis=1)].rename("top")
    where = table.groupby("station_id")[["name", "lat", "lon", "altitude"]].first()
    where["years"] = tops.groupby("station_id").size()
    seen = stations()[0]
    where = where[(where.years >= CONFIG["whole"]) & ~where.index.isin(seen.index)]
    away = apart(np.r_[where.lat, seen.lat], np.r_[where.lon, seen.lon])
    where["away"] = away[: len(where), len(where) :].min(1).round(2)
    where.astype({"years": int}).to_csv(HERE / "data/gauges.csv")
    tops = tops[tops.index.get_level_values("station_id").isin(where.index)]
    tops.to_csv(HERE / "data/gauge_years.csv")
    print(len(where), "gauges,", len(tops), "years")
