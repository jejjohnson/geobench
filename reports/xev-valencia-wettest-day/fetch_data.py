"""The wettest day of every month in València, from AEMET, and every day, from NOAA. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-valencia-wettest-day && env PYTHONPATH=../../src uv run python fetch_data.py

AEMET's table is in the project's storage, so the AZURE_STORAGE_* variables have to be set (`.env.example`). NOAA's
GHCN-Daily has the days of the same station and needs no login.
"""

import io
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NOAA = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    table = pd.read_parquet(
        io.BytesIO(read_stored(CONFIG["aemet"])),
        columns=[
            "station_id",
            "time",
            "precipitation_max",
            "precipitation_max_date",
            "precipitation_total",
            "lon",
            "lat",
        ],
    )
    for name in ("station", "inland"):
        months = table[table.station_id == CONFIG[name]].sort_values("time")
        months = pd.DataFrame(
            dict(
                month=months.time.dt.strftime("%Y-%m"),
                wettest=months.precipitation_max,
                day=months.precipitation_max_date.dt.strftime("%Y-%m-%d"),
                total=months.precipitation_total,
                lon=months.lon,
                lat=months.lat,
            )
        )
        months.to_csv(HERE / f"data/{name}.csv", index=False)
        print(f"{len(months)} months of {CONFIG[name]} from AEMET")
    days = pd.read_csv(io.BytesIO(download(NOAA.format(CONFIG["noaa"]))), dtype=str)
    days = days[(days.ELEMENT == "PRCP") & days.Q_FLAG.isna()]
    pd.DataFrame(
        dict(
            day=pd.to_datetime(days.DATE).dt.strftime("%Y-%m-%d"),
            rain=days.DATA_VALUE.astype(float) / 10,
        )
    ).to_csv(HERE / "data/noaa.csv", index=False)
    print(f"{len(days)} days from NOAA")
