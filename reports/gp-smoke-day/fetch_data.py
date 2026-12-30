"""How far one could see from the airports of the north-east, 5 to 9 June 2023. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with numpy,shapely,pyyaml python fetch_data.py

1. The routine reports (METAR and SPECI) of the airports, from NOAA's Integrated Surface Database (global-hourly at
   NCEI, no login). The visibility is read from the text of the report, because the decoded column holds 0 for some
   values, for example 3 1/2 miles.
2. The coast, the lakes and the borders: Natural Earth, 1:50 million, and places on land every 0.2 degrees.
"""

import csv
import io
import json
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, box, shape
from shapely.ops import unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
STATIONS = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
SERVICE = "https://www.ncei.noaa.gov/access/services/data/v1?dataset=global-hourly&stations={}&startDate=2023-06-05T00:00:00&endDate=2023-06-09T23:59:00&dataTypes=VIS,REM&format=csv"
NATURAL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_{}.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
START = datetime(*CONFIG["start"])
REPORT = re.compile(r"(?:METAR|SPECI) (?:COR )?(\w{4}) (\d\d)(\d\d)(\d\d)Z (.*)", re.S)
VISIBILITY = re.compile(r" (M)?(?:(\d+) )?(\d+)(?:/(\d+))? ?SM\b")


def fetch(url):
    for wait in (5, 20, 60, 0):
        try:
            return urllib.request.urlopen(url, timeout=300).read()
        except OSError:
            if not wait:
                raise
            time.sleep(wait)


def reports():
    """One row per report: station, hours since 5 June 0 UTC, miles, whether it says "less than", and whether nobody was there."""
    rows = csv.DictReader(io.StringIO(fetch(STATIONS).decode()))
    places = {
        r["USAF"] + r["WBAN"]: r
        for r in rows
        if r["LAT"]
        and r["LON"]
        and r["ICAO"]
        and SOUTH < float(r["LAT"]) < NORTH
        and WEST < float(r["LON"]) < EAST
        and r["END"] >= "20230610"
    }
    ids = list(places)
    with ThreadPoolExecutor(4) as pool:
        texts = pool.map(
            fetch,
            [SERVICE.format(",".join(ids[k : k + 15])) for k in range(0, len(ids), 15)],
        )
    kept, said, silent = defaultdict(dict), 0, 0
    for r in (
        r for text in texts for r in csv.DictReader(io.StringIO(text.decode("latin1")))
    ):
        found = (
            REPORT.search(r["REM"])
            if r["REPORT_TYPE"][:5] in ("FM-15", "FM-16")
            else None
        )
        if not found:
            continue
        name, day, hour, minute, text = found.groups()
        text = " " + text.split("RMK")[0]
        seen = VISIBILITY.search(text)
        if not seen:  # the sensor was silent
            silent += 1
            continue
        said += 1
        less, whole, top, under = seen.groups()
        miles = int(whole or 0) + int(top) / int(under or 1)
        hours = (
            datetime(2023, 6, int(day), int(hour), int(minute)) - START
        ).total_seconds() / 3600
        kept[name, r["STATION"]][hours] = (
            miles,
            less is not None,
            " AUTO " in text,
        )  # a correction replaces the report of the same minute
    names = sorted(kept)
    assert len({n for n, _ in names}) == len(names)
    print(
        said,
        "reports with a visibility,",
        silent,
        "without,",
        sum(map(len, kept.values())),
        "after removing repeats,",
        len(names),
        "stations",
    )
    table = np.array(
        [(i, h, *kept[n][h]) for i, n in enumerate(names) for h in sorted(kept[n])],
        float,
    )
    where = np.array(
        [
            (
                float(places[s]["LAT"]),
                float(places[s]["LON"]),
                float(places[s]["ELEV(M)"] or "nan"),
            )
            for _, s in names
        ]
    )
    spot = len(np.unique(where[:, :2], axis=0))
    print("different places:", spot)
    return dict(
        name=np.array([n for n, _ in names]),
        lat=where[:, 0],
        lon=where[:, 1],
        height=where[:, 2],
        station=table[:, 0].astype("i2"),
        hour=table[:, 1].round(4),
        miles=table[:, 2],
        less=table[:, 3].astype(bool),
        alone=table[:, 4].astype(bool),
    )


def lines(geometry, least=0.03):
    """The pieces of a geometry inside the window, simplified, as lon, lat in turn."""
    out = []
    for part in getattr(geometry, "geoms", [geometry]):
        for line in [part.exterior] if part.geom_type == "Polygon" else [part]:
            cut = (
                LineString(line.coords)
                .intersection(box(WEST, SOUTH, EAST, NORTH))
                .simplify(0.02)
            )
            for piece in getattr(cut, "geoms", [cut]):
                if piece.geom_type == "LineString" and piece.length > least:
                    out.append(np.array(piece.coords).round(3).ravel().tolist())
    return out


def ground():
    layer = lambda name: [
        shape(f["geometry"])
        for f in json.loads(fetch(NATURAL.format(name)))["features"]
    ]
    window = box(WEST, SOUTH, EAST, NORTH)
    land = unary_union(
        [
            g.buffer(0).intersection(window)
            for g in layer("land")
            if g.intersects(window)
        ]
    )
    lakes = [
        g.buffer(0) for g in layer("lakes") if g.intersects(window) and g.area > 0.05
    ]
    borders = [
        g
        for g in layer("admin_1_states_provinces_lines")
        + layer("admin_0_boundary_lines_land")
        if g.intersects(window)
    ]
    dry = land.difference(unary_union(lakes))
    lat, lon = np.meshgrid(
        np.arange(SOUTH + 0.1, NORTH, 0.2),
        np.arange(WEST + 0.1, EAST, 0.2),
        indexing="ij",
    )
    inside = contains_xy(dry, lon.ravel(), lat.ravel())
    big = [p for p in getattr(land, "geoms", [land]) if p.area > 0.02]
    return dict(
        coast=sum((lines(g) for g in big), []) + sum((lines(g) for g in lakes), []),
        borders=sum((lines(g) for g in borders), []),
    ), np.column_stack([lat.ravel()[inside], lon.ravel()[inside]])


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    drawn, places = ground()
    (folder / "land.json").write_text(json.dumps(drawn, separators=(",", ":")))
    np.savez_compressed(folder / "places.npz", land=places)
    np.savez_compressed(folder / "reports.npz", **reports())
