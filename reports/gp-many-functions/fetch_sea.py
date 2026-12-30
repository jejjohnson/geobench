"""Ten days of the Kuroshio from the web into `data/`. Run once; DVC keeps the result.

    pixi run -e records python reports/gp-many-functions/fetch_sea.py

Three public sources, none of which needs an account, for the same ten days as the first two tutorials
(5 to 14 February 2024), in the box 141 to 153° E and 30 to 42° N:

- `heights.csv`: the sea level above the geoid from seven altimeters. The anomaly and the mean it was
  taken from are both in the file of `../gp-four-forms/fetch_data.py`, and five readings in a row (about
  33 km) become one.
- `buoys.csv`: current and temperature of the drifting buoys of NOAA's Global Drifter Program, one mean
  a day so that the tides and the turning of the wind-driven current average out, with whether the buoy
  still had its drogue.
- `temperature.csv`: NOAA's daily quarter-degree map of the sea surface temperature on 10 February.
"""

import json
import re
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gp-four-forms"))
from fetch_data import DAYS, FOLDER, SATELLITES, START, STORE  # noqa: E402


CONFIG = read_settings(__file__)


EAST, NORTH = CONFIG["east"], CONFIG["north"]
IN_A_ROW = CONFIG["in_a_row"]
BUOYS = "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/experimental/gdp6h_ragged_dec24.zarr"
WARMTH = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr/202402/oisst-avhrr-v02r01.20240210.nc"


def read(address):
    with urllib.request.urlopen(address) as answer:
        return answer.read()


def heights():
    """The height of the sea (cm) along every pass, as means of `IN_A_ROW` readings."""
    wanted = []
    for satellite in SATELLITES:
        listing = read(
            f"{STORE}?list-type=2&prefix={FOLDER.format(satellite)}"
        ).decode()
        wanted += [
            (satellite, key)
            for key in sorted(re.findall(r"<Key>(.*?)</Key>", listing))[3:15]
        ]
    with ThreadPoolExecutor(12) as pool:
        files = list(pool.map(lambda pair: read(f"{STORE}/{pair[1]}"), wanted))
    tables = []
    for (satellite, _), raw in zip(wanted, files, strict=True):
        with netCDF4.Dataset("memory", memory=raw) as day:
            table = pd.DataFrame(
                {
                    name: np.ma.filled(day[name][:].astype(float), np.nan)
                    for name in (
                        "time",
                        "longitude",
                        "latitude",
                        "sla_unfiltered",
                        "mdt",
                    )
                }
            )
        tables.append(table.assign(satellite=satellite))
    table = pd.concat(tables)
    table["day"] = table["time"] - (START - pd.Timestamp("1950-01-01")).days
    table["height_cm"] = 100 * (table["sla_unfiltered"] + table["mdt"])
    table = table[
        table["day"].between(0, DAYS, inclusive="left")
        & table["longitude"].between(*EAST)
        & table["latitude"].between(*NORTH)
    ].dropna()
    table["pass"] = (
        (table["day"].diff().abs() > 0.01)
        | (table["satellite"] != table["satellite"].shift())
    ).cumsum()
    table["part"] = table.groupby("pass").cumcount() // IN_A_ROW
    groups = table.groupby(["satellite", "pass", "part"])
    means = groups[["day", "longitude", "latitude", "height_cm"]].mean()[
        groups.size() == IN_A_ROW
    ]
    return (
        means.reset_index()
        .drop(columns="part")
        .rename(columns={"longitude": "lon", "latitude": "lat"})
    )


def column(name, chunks=None):
    """Some chunks of one column of the drifter archive (a zarr folder, read by hand), NaN elsewhere."""

    about = json.loads(read(f"{BUOYS}/{name}/.zarray"))
    codec, size, total = (
        numcodecs.get_codec(about["compressor"]),
        about["chunks"][0],
        about["shape"][0],
    )
    out = np.full(-(-total // size) * size, np.nan)
    chunks = (
        range(-(-total // size))
        if chunks is None
        else sorted(
            {
                i
                for low, high in chunks
                for i in range(low // size, (high - 1) // size + 1)
            }
        )
    )

    def one(i):
        part = codec.decode(read(f"{BUOYS}/{name}/{i}"))
        for step in reversed(about["filters"] or []):
            part = numcodecs.get_codec(step).decode(part)
        out[i * size : (i + 1) * size] = np.frombuffer(part, about["dtype"])

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, chunks))
    return out[:total]


def buoys():
    """Daily means of every buoy with at least three positions that day."""
    begin = START.timestamp()
    rows = column("rowsize").astype(int)
    last = np.cumsum(rows)
    first = last - rows
    alive = (column("start_date") < begin + 10 * 86400) & ~(column("end_date") < begin)
    spans, names = (
        list(zip(first[alive], last[alive], strict=True)),
        column("id")[alive],
    )
    names_long = names.astype(np.int64)
    values = {
        name: column(name, spans)
        for name in ("time", "lon", "lat", "ve", "vn", "temp", "drogue_status")
    }
    table = pd.concat(
        pd.DataFrame({key: value[a:b] for key, value in values.items()}).assign(
            buoy=name
        )
        for name, (a, b) in zip(names_long, spans, strict=True)
    )
    table["day"] = (table["time"] - begin) / 86400
    table = table[
        table["day"].between(0, 10, inclusive="left")
        & (table["ve"].abs() < 5)
        & table["temp"].between(-3, 40)
    ]
    table["date"] = table["day"].astype(int)
    groups = table.groupby(["buoy", "date"])
    means = (
        groups[["day", "lon", "lat", "ve", "vn", "temp", "drogue_status"]]
        .mean()[groups.size() >= 3]
        .reset_index()
    )
    means = means[means["lon"].between(*EAST) & means["lat"].between(*NORTH)]
    return means.drop(columns="date").rename(
        columns={
            "ve": "east_ms",
            "vn": "north_ms",
            "temp": "temp_c",
            "drogue_status": "drogue",
        }
    )


def temperature():
    """The satellite map of the temperature on 10 February, °C."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(read(WARMTH))
        file.flush()
        with netCDF4.Dataset(file.name) as day:
            lat, lon, temp = (
                day["lat"][:].data,
                day["lon"][:].data,
                np.ma.filled(day["sst"][0, 0].astype(float), np.nan),
            )
    j, i = (
        np.flatnonzero((lat > NORTH[0]) & (lat < NORTH[1])),
        np.flatnonzero((lon > EAST[0]) & (lon < EAST[1])),
    )
    east, north = np.meshgrid(lon[i], lat[j])
    return pd.DataFrame(
        dict(lon=east.ravel(), lat=north.ravel(), temp_c=temp[np.ix_(j, i)].ravel())
    ).dropna()


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    for name, table in (
        ("heights", heights()),
        ("buoys", buoys()),
        ("temperature", temperature()),
    ):
        table.to_csv(
            HERE / f"data/{name}.csv",
            index=False,
            float_format="%.6g" if name == "temperature" else "%.6f",
        )
        print(
            name,
            len(table),
            table.describe().loc[["min", "max"]].round(2).to_string(),
            sep="\n",
        )
