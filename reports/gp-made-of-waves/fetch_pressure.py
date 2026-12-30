"""How `data/` was made: the air pressure at sea level from ships and buoys, from NOAA's archive, without an account.

    python fetch_pressure.py

NOAA's Global Marine data set (NCEI, archive 202110.tar.gz, 88 MB), 22 to 60° N and 180 to 120° W, 20 to 27 October 2021,
one reading per hour from each barometer (the median, if it reported more often). A buddy check then marks the readings
that no other barometer of the same hour confirms. Writes `data/pressure.npz`, one row a reading, and `data/land.json`,
the coast for the maps (Natural Earth, 1:50 million).
"""

import csv
import io
import json
import tarfile
import urllib.request
from datetime import datetime

import numpy as np
from model import HERE, flat, matern

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ARCHIVE = "https://www.ncei.noaa.gov/data/global-marine/archive/202110.tar.gz"
COAST = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
START, HOURS = datetime(*CONFIG["start"]), CONFIG["hours"]
KINDS = ("5", "6", "7")  # ships, moored buoys, drifting buoys
LIMIT = CONFIG[
    "limit"
]  # error bars that a reading may be away from what the others say


def reports(raw):
    """{(station, kind, hour): [(lat, lon, hPa), …]} of everything that floats in the box."""
    hourly = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as box:
        for file in box:
            west = file.name.split("/")[-1].split("_")[
                1:2
            ]  # boxes of 10 degrees: north_west_…
            if not west or not WEST <= float(west[0]) <= EAST:
                continue
            for row in csv.DictReader(io.TextIOWrapper(box.extractfile(file))):
                if (
                    row.get("PLATFORM_ID") not in KINDS
                    or not (row.get("SEA_LVL_PRES") or "").strip()
                ):
                    continue
                lat, lon = float(row["LATITUDE"]), float(row["LONGITUDE"])
                hour = round(
                    (datetime.fromisoformat(row["DATE"]) - START).total_seconds() / 3600
                )
                # "0" and "1": no duplicate, or the best one of several
                if (
                    SOUTH <= lat <= NORTH
                    and WEST <= lon <= EAST
                    and 0 <= hour < HOURS
                    and row["DUP_STATUS"] in ("0", "1")
                ):
                    reading = (lat, lon, float(row["SEA_LVL_PRES"]) / 10)
                    hourly.setdefault(
                        (row["STATION"], int(row["PLATFORM_ID"]), hour), []
                    ).append(reading)
    return hourly


def strange(rows):
    """Marks the readings far from what the others of the same hour say, the worst one first, until none is left.

    A wide guess on purpose: 15 hPa, 900 km, 1 hPa of noise and an unknown mean, so that a deep low is not strange.
    """
    marked = np.zeros(len(rows), bool)
    for hour in range(HOURS):
        mine = np.flatnonzero(rows[:, 0] == hour)
        while True:
            places = np.stack(flat(rows[mine, 1], rows[mine, 2]), axis=1) / 900
            apart = np.linalg.norm(places[:, None] - places[None], axis=2)
            inverse = np.linalg.inv(15**2 * matern(apart) + np.eye(len(mine)) + 100**2)
            off = np.abs(inverse @ (rows[mine, 3] - 1005)) / np.sqrt(np.diag(inverse))
            if off.max() < LIMIT:
                break
            marked[mine[off.argmax()]] = True
            mine = np.delete(mine, off.argmax())
    return marked


def clip(ring):
    """A ring of the coast inside the box and half a degree around it (Sutherland and Hodgman)."""
    for axis, edge, side in (
        (0, WEST - 0.5, 1),
        (0, EAST + 0.5, -1),
        (1, SOUTH - 0.5, 1),
        (1, NORTH + 0.5, -1),
    ):
        kept = []
        for a, b in zip([*ring[-1:], *ring[:-1]], ring, strict=True):
            a_in, b_in = side * (a[axis] - edge) >= 0, side * (b[axis] - edge) >= 0
            if a_in != b_in:
                k = (edge - a[axis]) / (b[axis] - a[axis])
                kept.append([a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])])
            if b_in:
                kept.append(b)
        ring = kept
    return ring


def coast():
    """The coast as flat lists of longitude and latitude to a tenth of a degree, without the small islands."""
    with urllib.request.urlopen(COAST) as answer:
        shapes = [f["geometry"] for f in json.load(answer)["features"]]
    polygons = [
        p
        for g in shapes
        for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"])
    ]
    found = []
    for ring in (np.array(clip(p[0])) for p in polygons):
        if len(ring) < 4 or np.prod(np.ptp(ring, axis=0)) < 0.4:
            continue
        points = [ring[0].round(1)]
        for point in ring[1:].round(1):
            if np.hypot(*(point - points[-1])) > 0.15:
                points.append(point)
        if len(points) > 3:
            found.append(np.concatenate(points).round(1).tolist())
    return found


if __name__ == "__main__":
    with urllib.request.urlopen(ARCHIVE) as answer:
        hourly = reports(answer.read())
    keys = sorted(hourly)
    stations = sorted({station for station, _, _ in keys})
    # (hour, lat, lon, hPa)
    rows = np.array(
        [
            [hour, *np.median(hourly[station, kind, hour], axis=0)]
            for station, kind, hour in keys
        ]
    )
    marked = strange(rows)
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/pressure.npz",
        stations=np.array(stations),
        station=np.array([stations.index(station) for station, _, _ in keys], np.int16),
        kind=np.array([kind for _, kind, _ in keys], np.int8),
        hour=rows[:, 0].astype(np.int16), lat=rows[:, 1], lon=rows[:, 2], hpa=rows[:, 3].round(2), strange=marked,
    )  # fmt: skip
    (HERE / "data/land.json").write_text(
        json.dumps(coast(), separators=(",", ":")) + "\n"
    )
    print(len(rows), "readings,", marked.sum(), "strange,", len(stations), "barometers")
