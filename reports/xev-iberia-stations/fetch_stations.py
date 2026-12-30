"""The wettest day of each month and year at AEMET's stations in mainland Spain and the Balearic Islands. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-iberia-stations && env PYTHONPATH=../../src:../xev-three-tails:../xev-moving-heat uv run python fetch_stations.py

AEMET's table is in the project's storage, so the AZURE_STORAGE_* variables have to be set (`.env.example`).
"""

import io

import pandas as pd
from network import HERE, apart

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
    months = months[months.notna().all(axis=1)]
    where = table.groupby("station_id")[["name", "lat", "lon", "altitude"]].first()
    where["years"] = months.groupby("station_id").size()
    where = where[where.years >= CONFIG["whole"]]
    where = where.sort_values("years", ascending=False, kind="stable")
    away, keep = apart(where.lat, where.lon), []
    for i in range(len(where)):
        if all(away[i, j] >= CONFIG["apart"] for j in keep):
            keep.append(i)
    print(len(where), "stations with enough years, and", len(keep), "of them apart")
    where = where.iloc[keep].sort_index()
    months = months[months.index.get_level_values("station_id").isin(where.index)]
    where.astype({"years": int}).to_csv(HERE / "data/stations.csv")
    months.to_csv(HERE / "data/months.csv")
    print(len(months), "years")
