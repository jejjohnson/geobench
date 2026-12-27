"""Two years of one track over the Mozambique Channel. No account is needed; it takes about a minute.

    env PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,pyyaml,shapely python fetch_data.py FOLDER

FOLDER keeps the daily files (about 150 MB, not tracked). Copernicus Marine's along-track sea level
(SEALEVEL_GLO_PHY_L3_MY_008_062), Sentinel-6A. The satellite comes back to the same track every 9.9156 days,
so we only take the days on which it does. Writes `data/passes.npz`, and the coast for the map (Natural Earth, 1:10 million)
as `data/land.json`.
"""

import datetime as dt
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
from shapely.geometry import box, shape

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
SEA = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/cmems_obs-sl_glo_phy-ssh_my_s6a-lr-l3-duacs_PT1S_202411/{:%Y/%m}/"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
# the channel, between Mozambique and Madagascar
SOUTH, NORTH, WEST, EAST = (CONFIG[k] for k in ("south", "north", "west", "east"))
FIRST, VISITS = dt.datetime(*CONFIG["first"]), CONFIG["visits"]
REPEAT = 9.91564  # days, of the orbit
COLUMNS = "time", "latitude", "longitude", "sla_unfiltered", "track", "cycle"


def day_of(folder, day, cache={}):
    """All readings of the channel on one day, as (reading, column)."""
    month = SEA.format(day)
    if month not in cache:
        with urllib.request.urlopen(
            f"{STORE}?list-type=2&prefix={month}", timeout=60
        ) as page:
            cache[month] = re.findall("<Key>(.*?)</Key>", page.read().decode())
    keys = [k for k in cache[month] if f"_{day:%Y%m%d}_" in k]
    if not keys:
        return np.empty((0, len(COLUMNS)))
    file = folder / Path(keys[0]).name
    if not file.exists():
        with urllib.request.urlopen(f"{STORE}/{keys[0]}", timeout=120) as page:
            file.write_bytes(page.read())
    return file


def read(file):
    if isinstance(file, np.ndarray):
        return file
    with netCDF4.Dataset(file) as z:
        a = np.stack([np.ma.filled(z[c][:].astype(float), np.nan) for c in COLUMNS], 1)
    return a[
        (a[:, 1] > SOUTH) & (a[:, 1] < NORTH) & (a[:, 2] > WEST) & (a[:, 2] < EAST)
    ]


def many(folder, days):
    for day in {d.replace(day=1) for d in days}:
        day_of(folder, day)  # the listing of the month, once
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(lambda d: day_of(folder, d), days))
    return np.concatenate(
        [read(f) for f in files]
    )  # one at a time: netCDF4 does not like threads


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    first = many(folder, [FIRST + dt.timedelta(days=k) for k in range(10)])
    tracks, counts = np.unique(first[:, 4], return_counts=True)
    print({int(t): int(c) for t, c in zip(tracks, counts, strict=True)})
    track = tracks[np.argmax(counts)] if len(sys.argv) < 3 else float(sys.argv[2])
    when = np.median(first[first[:, 4] == track, 0])  # days since 1950
    dates = [
        dt.datetime(1950, 1, 1) + dt.timedelta(days=when + k * REPEAT)
        for k in range(VISITS)
    ]
    table = many(
        folder,
        sorted({d.replace(hour=0, minute=0, second=0, microsecond=0) for d in dates}),
    )
    table = table[table[:, 4] == track]
    table = table[np.argsort(table[:, 0])]
    (Path(__file__).parent / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        Path(__file__).parent / "data/passes.npz",
        day=table[:, 0],
        lat=table[:, 1].astype("float32"),
        lon=table[:, 2].astype("float32"),
        height=(100 * table[:, 3]).astype("float32"),
        cycle=table[:, 5].astype(int),
        track=int(track),
    )
    c, n = np.unique(table[:, 5], return_counts=True)
    print(
        "track",
        track,
        "visits",
        len(c),
        "readings",
        n,
        "lat",
        table[:, 1].min(),
        table[:, 1].max(),
    )
    with urllib.request.urlopen(LAND, timeout=120) as page:
        world = json.load(page)
    land, frame = [], box(WEST - 2, SOUTH, EAST + 3, NORTH)
    for feature in world["features"]:
        piece = shape(feature["geometry"]).intersection(frame).simplify(0.05)
        for part in getattr(piece, "geoms", [piece]):
            if part.geom_type == "Polygon" and part.area > 0.01:
                land.append([round(v, 2) for xy in part.exterior.coords for v in xy])
    (Path(__file__).parent / "data/land.json").write_text(json.dumps(land))
    print(len(land), "pieces of land")
