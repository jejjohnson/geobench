"""Wave heights of the buoys off the northeast of the United States, winter 2021 to 2022, from the web into `data/`. Run
once; DVC keeps the result.

    env PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,pyyaml,shapely python reports/gp-new-buoy/fetch_data.py

NOAA's National Data Buoy Center through NCEI, without an account: a file of one or two megabytes for a buoy and a month.

- `waves.npz`: `height` (buoys, three-hourly steps) in m, NaN in the holes, from `start` on, with `name`, `lat`, `lon`.
- `land.json`: the coast for the map (Natural Earth, 1:50 million).
"""

import json
import re
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
from shapely.geometry import box, shape

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
SERVER = "https://www.ncei.noaa.gov/data/oceans/ndbc/cmanwx"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_land.geojson"
FRAME, BUOYS, MONTHS = CONFIG["frame"], CONFIG["buoys"], CONFIG["months"]
START, STOP = CONFIG["start"], CONFIG["stop"]
STEP = 3 * 3600  # seconds
FIRST, LAST = (
    np.datetime64(d).astype("datetime64[s]").astype(int) for d in (START, STOP)
)


def groups(node):
    yield node
    for child in node.groups.values():
        yield from groups(child)


def month(job):
    """The readings of one buoy in one month: seconds since 1970, and wave height in metres."""
    buoy, when, listing = job
    found = re.findall(rf"NDBC_{buoy}_\d+_D\d+_v\d+\.nc", listing)
    if not found:
        return buoy, None
    with (
        urllib.request.urlopen(f"{SERVER}/{when}/{found[-1]}", timeout=100) as answer,
        tempfile.NamedTemporaryFile(suffix=".nc") as file,
    ):
        file.write(answer.read())
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            for node in groups(nc):
                for name, v in node.variables.items():
                    if name == "significant_wave_height":
                        good = np.ma.filled(v[:].astype(float), np.nan)
                        time = np.ma.filled(
                            nc[v.dimensions[0]][:].astype(float), np.nan
                        )
                        place = [
                            float(
                                np.nanmedian(
                                    np.ma.filled(
                                        g.variables[k][:].astype(float), np.nan
                                    )
                                )
                            )
                            for k in ("latitude", "longitude")
                            for g in groups(nc)
                            if k in g.variables
                        ][:]
                        return buoy, (time, good, place[0], place[-1])
    return buoy, None


if __name__ == "__main__":
    jobs = []
    for when in MONTHS:
        with urllib.request.urlopen(f"{SERVER}/{when}/", timeout=60) as answer:
            listing = answer.read().decode()
        jobs += [(buoy, when, listing) for buoy in BUOYS]
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(month, jobs))
    edges = np.arange(FIRST, LAST + 1, STEP)
    height, lat, lon, names = [], [], [], []
    for buoy in BUOYS:
        mine = [p for b, p in parts if b == buoy and p]
        if not mine:
            print(buoy, "nothing", file=sys.stderr)
            continue
        time, value = (np.concatenate([p[i] for p in mine]) for i in (0, 1))
        good = np.isfinite(value) & (value > 0.05) & (value < 20)
        # the mean of the readings of every three hours
        total, count = (
            np.histogram(time[good], edges, weights=w)[0] for w in (value[good], None)
        )
        height.append(np.where(count > 0, total / np.maximum(count, 1), np.nan))
        lat.append(mine[0][2]), lon.append(mine[0][3]), names.append(buoy)
        print(
            buoy,
            lat[-1],
            lon[-1],
            "holes:",
            int((count == 0).sum()),
            "of",
            len(count),
            "median",
            np.nanmedian(height[-1]).round(2),
            "sd of log",
            np.nanstd(np.log(height[-1])).round(2),
        )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/waves.npz",
        height=np.array(height, "float32").round(3),
        lat=lat,
        lon=lon,
        name=names,
        start=START,
    )
    with urllib.request.urlopen(LAND, timeout=120) as page:
        world, land = json.load(page), []
    for feature in world["features"]:
        piece = (
            shape(feature["geometry"])
            .buffer(0)
            .intersection(box(*FRAME))
            .simplify(0.02)
        )
        for part in getattr(piece, "geoms", [piece]):
            if part.geom_type == "Polygon" and part.area > 0.005:
                land.append([round(v, 2) for xy in part.exterior.coords for v in xy])
    (HERE / "data/land.json").write_text(json.dumps(land))
