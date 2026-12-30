"""Sixty days of sea level south of Africa from the web into `data/`. Run once; DVC keeps the result.

    pixi run -e records python reports/gp-space-time/fetch_sea.py

The sea level anomaly from seven altimeters (Copernicus Marine, SEALEVEL_GLO_PHY_L3_MY_008_062, unfiltered,
no account needed), 5 February to 4 April 2024, in the box 8 to 20° E and 44 to 36° S:

- `heights.csv`: five readings in a row (about 33 km) become one. A pass crosses the box in about two
  minutes, so all its readings get the pass's mean day.
- `counts.json`: how many readings and passes there were before the averaging, for each satellite.
"""

import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gp-four-forms"))
from fetch_data import FOLDER, SATELLITES, START, STORE  # noqa: E402


CONFIG = read_settings(__file__)


EAST, NORTH, DAYS, IN_A_ROW = (
    CONFIG["east"],
    CONFIG["north"],
    CONFIG["days"],
    CONFIG["in_a_row"],
)


def read(address):
    with urllib.request.urlopen(address) as answer:
        return answer.read()


def days_of(satellite):
    """The addresses of the satellite's daily files. The files are named by date; a day may be missing."""
    keys = []
    for month in ("02", "03", "04"):
        listing = read(
            f"{STORE}?list-type=2&prefix={FOLDER.format(satellite).replace('/02/', f'/{month}/')}"
        ).decode()
        keys += re.findall(r"<Key>(.*?)</Key>", listing)
    dates = [pd.Timestamp(re.findall(r"_(\d{8})_", key)[0]) for key in keys]
    return [
        key
        for key, date in zip(keys, dates, strict=True)
        if -1 <= (date - START).days <= DAYS
    ]


def in_the_box(satellite, raw):
    with netCDF4.Dataset("memory", memory=raw) as day:
        table = pd.DataFrame(
            {
                name: np.ma.filled(day[name][:].astype(float), np.nan)
                for name in ("time", "longitude", "latitude", "sla_unfiltered")
            }
        )
    # some files count longitudes from 0 to 360 and some from -180 to 180
    table["longitude"] = (table["longitude"] + 180) % 360 - 180
    return table[
        table["longitude"].between(*EAST) & table["latitude"].between(*NORTH)
    ].assign(satellite=satellite)


if __name__ == "__main__":
    wanted = [
        (satellite, key)
        for satellite in SATELLITES
        for key in sorted(days_of(satellite))
    ]
    with ThreadPoolExecutor(12) as pool:
        files = list(pool.map(lambda pair: read(f"{STORE}/{pair[1]}"), wanted))
    table = pd.concat(
        [
            in_the_box(satellite, raw)
            for (satellite, _), raw in zip(wanted, files, strict=True)
        ]
    ).dropna()
    table["day"] = table["time"] - (START - pd.Timestamp("1950-01-01")).days
    table = table[table["day"].between(0, DAYS, inclusive="left")]
    table["pass"] = (
        (table["day"].diff().abs() > 0.01)
        | (table["satellite"] != table["satellite"].shift())
    ).cumsum()
    table["height_cm"] = 100 * table["sla_unfiltered"]
    table["part"] = table.groupby("pass").cumcount() // IN_A_ROW
    groups = table.groupby(["satellite", "pass", "part"], sort=False)
    means = (
        groups[["longitude", "latitude", "height_cm"]]
        .mean()[groups.size() == IN_A_ROW]
        .reset_index()
    )
    means["day"] = means["pass"].map(table.groupby("pass")["day"].mean())
    means["pass"] = pd.factorize(means["pass"])[0]
    means = means[
        ["satellite", "pass", "day", "longitude", "latitude", "height_cm"]
    ].rename(columns={"longitude": "lon", "latitude": "lat"})
    (HERE / "data").mkdir(exist_ok=True)
    means.to_csv(HERE / "data/heights.csv", index=False, float_format="%.5f")
    counts = {
        name: dict(
            readings=int((table["satellite"] == name).sum()),
            means=int(len(part)),
            passes=int(part["pass"].nunique()),
            days=sum(s == name for s, _ in wanted),
        )
        for name, part in means.groupby("satellite", sort=False)
    }
    (HERE / "data/counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(
        json.dumps(counts, indent=1),
        len(means),
        means["pass"].nunique(),
        means.describe().round(2),
        sep="\n",
    )
