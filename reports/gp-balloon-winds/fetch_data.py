"""Winds and heights from the weather balloons of North America. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml python fetch_data.py

Two public sources, no login: the Integrated Global Radiosonde Archive (IGRA 2) of NOAA's NCEI, a file for each station,
and the outlines of land, lakes and states of Natural Earth.
"""

import io
import json
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
ARCHIVE = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive"
OUTLINES = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_110m_"
read = lambda url: urllib.request.urlopen(url, timeout=120).read()


def stations():
    """Name, latitude and longitude of the stations of the box that have a file for this year."""
    there = set(
        re.findall(
            rf"([A-Z0-9]{{11}})-data-beg{CONFIG['year']}",
            read(f"{ARCHIVE}/access/data-y2d/").decode(),
        )
    )
    rows = []
    for line in read(f"{ARCHIVE}/doc/igra2-station-list.txt").decode().splitlines():
        name, lat, lon = line[:11], line[12:20].strip(), line[21:30].strip()
        if (
            name in there
            and lat
            and lon
            and CONFIG["lat"][0] < float(lat) < CONFIG["lat"][1]
            and CONFIG["lon"][0] < float(lon) < CONFIG["lon"][1]
        ):
            rows.append((name, float(lat), float(lon)))
    return rows


def soundings(name):
    """Of one station: (days since the new year, level, height [m], direction [degrees], speed [m/s]), a row a level."""
    raw = read(f"{ARCHIVE}/access/data-y2d/{name}-data-beg{CONFIG['year']}.txt.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as file:
        text = file.read(file.namelist()[0]).decode()
    rows, when = [], None
    levels = {100 * p: p for p in CONFIG["levels"]}
    for line in text.splitlines():
        if line[0] == "#":
            hour = int(line[24:26])
            date = np.datetime64(
                f"{line[13:17]}-{line[18:20]}-{line[21:23]}"
            ) - np.datetime64(f"{CONFIG['year']}-01-01")
            when = date.astype(int) + hour / 24 if hour in CONFIG["hours"] else None
        elif when is not None and line[0] == "1" and int(line[9:15]) in levels:
            height, direction, speed = (
                int(line[16:21]),
                int(line[40:45]),
                int(line[46:51]),
            )
            if height > -8000 and direction >= 0 and speed >= 0:
                rows.append(
                    (when, levels[int(line[9:15])], height, direction, speed / 10)
                )
    return rows


def lines(name):
    """Longitudes and latitudes of all lines of a layer, with a row of nan after each line."""
    found = []

    def walk(part):
        if isinstance(part[0][0], float | int):
            found.append(
                np.concatenate([np.array(part, float)[:, :2], [[np.nan, np.nan]]])
            )
        else:
            for piece in part:
                walk(piece)

    for feature in json.loads(read(f"{OUTLINES}{name}.geojson"))["features"]:
        walk(feature["geometry"]["coordinates"])
    return np.concatenate(found)


if __name__ == "__main__":
    found = stations()
    with ThreadPoolExecutor(12) as pool:
        tables = list(pool.map(soundings, [row[0] for row in found]))
    times = np.arange(0, 366, 0.5)
    kept = np.full(
        (len(found), len(times), len(CONFIG["levels"]), 3), np.nan, np.float32
    )
    for s, table in enumerate(tables):
        for when, level, *values in table:
            kept[s, int(round(2 * when)), CONFIG["levels"].index(level)] = values
    full = np.isfinite(kept[..., 0]).any((1, 2))
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/balloons.npz",
        name=np.array([r[0] for r in found])[full],
        lat=np.array([r[1] for r in found])[full],
        lon=np.array([r[2] for r in found])[full],
        day=times,
        level=CONFIG["levels"],
        sounding=kept[full],
    )
    print(full.sum(), "stations,", np.isfinite(kept[..., 0]).sum(), "levels")
    np.savez_compressed(
        HERE / "data/outlines.npz",
        **{
            k: lines(name).astype(np.float32)
            for k, name in (
                ("land", "land"),
                ("lakes", "lakes"),
                ("states", "admin_1_states_provinces_lines"),
            )
        },
    )
