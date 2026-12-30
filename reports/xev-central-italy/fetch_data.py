"""The quakes of Central Italy from 15 August 2016 to 15 August 2017 (Tan, Waldhauser and Ellsworth 2021). Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-central-italy && env PYTHONPATH=../../src uv run python fetch_data.py

`quakes.csv` has a row for each quake from the smallest magnitude on, in the order of time: when (UTC), where, how deep (km) and its moment magnitude.
"""

import hashlib
import io
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)

if __name__ == "__main__":
    raw = download(CONFIG["source"])
    if hashlib.md5(raw).hexdigest() != CONFIG["md5"]:
        raise ValueError("the file isn't the one that the pages were written with")
    table = pd.read_csv(io.BytesIO(raw))
    print(len(table), "rows")
    # `split` marks what its authors think is a second copy of another quake
    table = table[(table.split == 0) & (table.mw >= CONFIG["smallest"])]
    when = pd.to_datetime(table[["year", "month", "day", "hour", "minute"]])
    table["time"] = when + pd.to_timedelta(table.second, unit="s")
    table = table.sort_values("time")[["time", "lat", "lon", "dep", "mw"]]
    (HERE / "data").mkdir(exist_ok=True)
    table.to_csv(HERE / "data/quakes.csv", index=False, float_format="%.4f")
    print(len(table), "kept")
