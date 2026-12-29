"""The hottest day of every month at Seville airport, from AEMET and from NOAA. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-seville-hottest-day && env PYTHONPATH=../../src uv run python fetch_data.py

AEMET's table is in the project's storage, so the AZURE_STORAGE_* variables have to be set (`.env.example`). NOAA's
GHCN-Daily has the days of the same station and needs no login.
"""

import io
import os
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NOAA = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"


def stored(path):
    """A file of the project's storage."""
    account, container, folder, token = (os.environ[f"AZURE_STORAGE_{k}"].strip("/ ") for k in ("ACCOUNT", "CONTAINER", "FOLDER", "SAS_TOKEN"))
    return download(f"https://{account}.blob.core.windows.net/{container}/{folder}/{path}?{token.lstrip('?')}")


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    months = pd.read_parquet(io.BytesIO(stored(CONFIG["aemet"])), columns=["station_id", "time", "temperature_max", "temperature_max_date"])
    months = months[months.station_id == CONFIG["station"]].sort_values("time")
    months = pd.DataFrame(dict(month=months.time.dt.strftime("%Y-%m"), highest=months.temperature_max, day=months.temperature_max_date.dt.strftime("%Y-%m-%d")))
    months.to_csv(HERE / "data/aemet.csv", index=False)
    days = pd.read_csv(io.BytesIO(download(NOAA.format(CONFIG["noaa"]))), dtype=str)
    days = days[(days.ELEMENT == "TMAX") & days.Q_FLAG.isna()]
    pd.DataFrame(dict(day=pd.to_datetime(days.DATE).dt.strftime("%Y-%m-%d"), highest=days.DATA_VALUE.astype(float) / 10)).to_csv(HERE / "data/noaa.csv", index=False)
    print(f"{len(months)} months from AEMET, {len(days)} days from NOAA")
