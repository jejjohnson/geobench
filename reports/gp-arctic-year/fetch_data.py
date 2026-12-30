"""Daily mean temperatures of Longyearbyen (Svalbard, 78.2° N). Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml python fetch_data.py

One public source, no login: NOAA's Global Surface Summary of the Day, a file for each station and year.
"""

import csv
import datetime as dt
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
SOURCE = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access"


def one_year(year):
    rows = []
    for r in csv.DictReader(
        io.StringIO(
            urllib.request.urlopen(
                f"{SOURCE}/{year}/{CONFIG['station']}.csv", timeout=120
            )
            .read()
            .decode()
        )
    ):
        fahrenheit = float(r["TEMP"])
        if fahrenheit < 900 and int(r["TEMP_ATTRIBUTES"]) >= CONFIG["reports"]:
            rows.append(
                (
                    year,
                    dt.date.fromisoformat(r["DATE"]).timetuple().tm_yday,
                    (fahrenheit - 32) / 1.8,
                )
            )
    return rows


if __name__ == "__main__":
    first, last = CONFIG["years"]
    with ThreadPoolExecutor(8) as pool:
        rows = np.array(
            [r for year in pool.map(one_year, range(first, last + 1)) for r in year]
        )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/days.npz",
        year=rows[:, 0].astype(int),
        day=rows[:, 1],
        celsius=rows[:, 2].astype(np.float32),
    )
    print(len(rows), "days")
