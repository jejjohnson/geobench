"""On which days did lightning strike around Cape Canaveral, 1987 to 2025? Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with numpy,shapely,pyyaml python fetch_data.py

1. Strikes to the ground a day in squares of 0.1 degrees over the United States and the sea around, from Vaisala's
   network (NLDN): the open daily summaries of NOAA's Severe Weather Data Inventory at NCEI, 39 files, 370 MB.
2. Thunder in the reports of the airfield beside the launch pads (KTTS), 2010 to 2024: NOAA's Integrated Surface
   Database, public bucket. It judges the days that the first archive has lost.
3. The coast: Natural Earth, 1:10 million.

None of them needs a login.
"""

import csv
import datetime as dt
import gzip
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, box, shape

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
STRIKES = "https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2/nldn-tiles-{}.csv.gz"
REPORTS = "https://noaa-global-hourly-pds.s3.amazonaws.com/{}/74794612886.csv"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
START, END = dt.date(*CONFIG["start"]), dt.date(*CONFIG["end"])
DAYS = (END - START).days + 1
PADS = CONFIG["pads"]  # Kennedy Space Center: the middle of its cell
WEST, SOUTH = CONFIG["west"], CONFIG["south"]  # the lower left tile
ROWS, COLUMNS = CONFIG["rows"], 36  # cells of 3 by 3 tiles, 0.3 degrees
THUNDER = re.compile(r"(?:^|\s)(?:\+|-|VC)?TS(?:RA|GR|GS|PL|SN|DZ)*(?=\s|$)")


def fetch(url):
    return urllib.request.urlopen(url, timeout=900).read()


def number(date):
    return (dt.date(int(date[:4]), int(date[4:6]), int(date[6:8])) - START).days


def year(y):
    """The strikes of a year: which days are in the file at all, and which cells had one or more."""
    seen, struck, tiles = (
        np.zeros(DAYS, bool),
        np.zeros((DAYS, ROWS, COLUMNS), bool),
        set(),
    )
    for line in gzip.decompress(fetch(STRIKES.format(y))).decode().splitlines():
        if line[0] == "#":
            continue
        date, lon, lat, _ = line.split(",")
        day = number(date)
        seen[day] = True
        i, j = round((float(lat) - SOUTH) * 10), round((float(lon) - WEST) * 10)
        if 0 <= i < 3 * ROWS and 0 <= j < 3 * COLUMNS:
            assert (day, i, j) not in tiles  # no tile twice
            tiles.add((day, i, j))
            struck[day, i // 3, j // 3] = True
    return seen, struck


def thunder(y):
    """For each day of a year whether the airfield reported thunder: 1, 0, or -1 if it sent fewer than 20 reports."""
    count, heard = np.zeros(DAYS, int), np.zeros(DAYS, bool)
    for r in csv.DictReader(io.StringIO(fetch(REPORTS.format(y)).decode())):
        day = (dt.date.fromisoformat(r["DATE"][:10]) - START).days
        count[day] += 1
        heard[day] |= bool(THUNDER.search(r["REM"].split("RMK")[0]))
    return np.where(count >= 20, heard, -1)


def coast():
    window, out = (
        box(
            WEST - 0.3,
            SOUTH - 0.3,
            WEST + 0.3 * COLUMNS + 0.3,
            SOUTH + 0.3 * ROWS + 0.3,
        ),
        [],
    )
    for f in json.loads(fetch(LAND))["features"]:
        g = shape(f["geometry"])
        for part in getattr(g, "geoms", [g]):
            cut = LineString(part.exterior.coords).intersection(window).simplify(0.01)
            out += [
                np.array(p.coords).round(3).ravel().tolist()
                for p in getattr(cut, "geoms", [cut])
                if p.geom_type == "LineString" and p.length > 0.12
            ]
    return out


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    seen, struck = np.zeros(DAYS, bool), np.zeros((DAYS, ROWS, COLUMNS), bool)
    with ThreadPoolExecutor(3) as pool:
        for s, k in pool.map(year, range(START.year, END.year + 1)):
            seen |= s
            struck |= k
        heard = np.full(DAYS, -1)
        for h in pool.map(thunder, range(2010, 2025)):
            heard = np.maximum(heard, h)
    lat, lon = (
        SOUTH + 0.1 + 0.3 * np.arange(ROWS),
        WEST + 0.1 + 0.3 * np.arange(COLUMNS),
    )
    pads = int(np.abs(lat - PADS[0]).argmin()), int(np.abs(lon - PADS[1]).argmin())
    assert np.allclose([lat[pads[0]], lon[pads[1]]], PADS)
    # an archive could hold a day twice under two dates
    busy = [d for d in range(DAYS) if struck[d].sum() > 20]
    assert len({struck[d].tobytes() for d in busy}) == len(busy)
    print(
        seen.sum(),
        "days,",
        DAYS - seen.sum(),
        "without a file entry;",
        struck[:, pads[0], pads[1]].sum(),
        "with lightning at the pads;",
        (heard >= 0).sum(),
        "days of the airfield",
    )
    np.savez_compressed(
        folder / "lightning.npz",
        struck=np.packbits(struck),
        seen=seen,
        lat=lat,
        lon=lon,
        pads=pads,
        thunder=heard.astype("i1"),
    )
    (folder / "land.json").write_text(json.dumps(coast(), separators=(",", ":")))
