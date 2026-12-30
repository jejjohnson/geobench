"""The nights of València, from NOAA. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-valencia-storms && env PYTHONPATH=../../src uv run python fetch_data.py

The rain of the same station is in `../xev-valencia-wettest-day/data/noaa.csv`.
"""

import io
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NOAA = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    days = pd.read_csv(io.BytesIO(download(NOAA.format(CONFIG["noaa"]))), dtype=str)
    days = days[(days.ELEMENT == "TMIN") & days.Q_FLAG.isna()]
    pd.DataFrame(
        dict(
            day=pd.to_datetime(days.DATE).dt.strftime("%Y-%m-%d"),
            lowest=days.DATA_VALUE.astype(float) / 10,
        )
    ).to_csv(HERE / "data/nights.csv", index=False)
    print(f"{len(days)} nights from NOAA")
