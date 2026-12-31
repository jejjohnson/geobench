"""The surface of the sea off Valencia, month by month, and the wettest day of each autumn month at the gauges along the Mediterranean coast of Spain. Run by hand: the result is `sea/`, kept by DVC.

    cd reports/xev-iberia-drivers && env PYTHONPATH=../../src uv run python fetch_local_sea.py

The AZURE_STORAGE_* variables have to be set (`.env.example`), and `../xev-seven-cases/data` has to be there for the coast line.
"""

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from geobench.core.download import download
from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


def water(month):
    """The mean temperature of the box in a month, °C, weighted by the area of its cells."""
    raw = download(CONFIG["water"].format(month.strftime("%Y%m")))
    engine = "scipy" if raw[:3] == b"CDF" else "h5netcdf"
    box = {k: slice(*v) for k, v in CONFIG["box"].items()}
    with xr.open_dataset(io.BytesIO(raw), engine=engine, decode_times=False) as globe:
        sst = globe.sst.squeeze(drop=True).rename(lat="latitude", lon="longitude")
        sst = sst.sel(box).load()
    return float(sst.weighted(np.cos(np.radians(sst.latitude))).mean())


def to_the_sea(lat, lon):
    """The distance to the middle of the nearest cell of the Mediterranean, km."""
    cells = np.load(HERE.parent / "xev-seven-cases/data/sea.npz")
    away = local_map(cells["latitude"], cells["longitude"], (lat, lon))
    return float(np.linalg.norm(away, axis=-1).min())


def gauges():
    """The wettest day of each autumn month at the gauges near the coast that have enough years."""
    coast, (first, last) = CONFIG["coast"], CONFIG["years"]
    table = pd.read_parquet(io.BytesIO(read_stored(CONFIG["aemet"])))
    table = table[
        table.year.between(first, last)
        & table.month.isin(CONFIG["autumn"])
        & table.precipitation_max.notna()
        & table.lat.between(*coast["latitude"])
        & (table.lon > coast["west"])
        & (table.altitude < coast["height"])
    ]
    years = table.groupby("station_id").year.transform("nunique")
    table = table[years >= coast["least"]]
    places = table.drop_duplicates("station_id").set_index("station_id")
    away = pd.Series({k: to_the_sea(p.lat, p.lon) for k, p in places.iterrows()})
    table = table[table.station_id.map(away) < coast["reach"]]
    kept = [
        "station_id",
        "name",
        "lat",
        "lon",
        "altitude",
        "year",
        "month",
        "precipitation_max",
    ]
    table = table[kept].rename(columns={"precipitation_max": "top"})
    return table.sort_values(["station_id", "year", "month"])


if __name__ == "__main__":
    (HERE / "sea").mkdir(exist_ok=True)
    months = pd.period_range(*CONFIG["months"], freq="M", name="month")
    with ThreadPoolExecutor(CONFIG["threads"]) as pool:
        sst = pd.Series(list(pool.map(water, months)), months, name="sst")
    sst.round(3).to_csv(HERE / "sea/water.csv")
    table = gauges()
    table.to_csv(HERE / "sea/gauges.csv", index=False)
    print(
        table.station_id.nunique(),
        "gauges,",
        len(table),
        "months;",
        len(sst),
        "months of the sea",
    )
