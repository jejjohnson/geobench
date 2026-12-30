"""The hottest day of each summer at AEMET stations with long records, for tutorial 13.5. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-spatial-fields && env PYTHONPATH=../../src:../xev-iberia-stations uv run python fetch_heat.py

AEMET's table is in the project's storage, so the AZURE_STORAGE_* variables have to be set (`.env.example`).
"""

import io

import pandas as pd
from fields import HERE
from network import apart

from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    table = pd.read_parquet(io.BytesIO(read_stored(CONFIG["aemet"])))
    first, last = CONFIG["months"]
    table = table[
        table.year.between(*CONFIG["years"])
        & table.month.between(first, last)
        & (table.lat > CONFIG["south"])
    ]
    months = table.pivot_table(
        index=["station_id", "year"],
        columns="month",
        values="temperature_max",
        aggfunc="max",
    )
    tops = months.max(axis=1)[months.notna().all(axis=1)].rename("top")
    where = table.groupby("station_id")[["name", "lat", "lon", "altitude"]].first()
    where["years"] = tops.groupby("station_id").size()
    where = where[where.years >= CONFIG["whole"]]
    where = where.sort_values("years", ascending=False, kind="stable")
    # of two stations that are close, the longer record stays
    away, kept = apart(where.lat, where.lon), []
    for i in range(len(where)):
        if all(away[i, j] >= CONFIG["apart"] for j in kept):
            kept.append(i)
    where = where.iloc[sorted(kept)].sort_index()
    where.astype({"years": int}).to_csv(HERE / "data/heat.csv")
    tops = tops[tops.index.get_level_values("station_id").isin(where.index)]
    tops.to_csv(HERE / "data/heat_years.csv")
    # the hottest day of each month of these summers, for the figures
    months = months.loc[tops.index].stack().rename("top")
    months.to_csv(HERE / "data/heat_months.csv")
    print(len(where), "stations,", len(tops), "summers")
