"""How `data/warming.npz` was made: `PYTHONPATH=../../src uvx --with h5py --with pyyaml --with numpy --with scipy python fetch_warming.py`.

Radio occultation: a receiver in a low orbit watches a navigation satellite set behind the Earth, and how much the air
bends the signal gives the temperature on the way down. UCAR's retrievals of eight missions lie in a public bucket of
AWS (gnss-ro-data, no login), one NetCDF file a profile: about 140,000 files of 47 kB for 25 days. Of each file only the
temperature at 10 hPa is kept, about 31 km up.

A check then marks the profiles that are far from what the 20 closest others say (`strange`).

One row a profile: `mission` (its number in `missions`), `hour` since 21 December 2020 00:00 UTC, `lat`, `lon`, `kelvin`.

`data/land.json` is the coast for the maps (Natural Earth, 1:110 million): flat lists of longitude and latitude.
"""

import datetime
import http.client
import io
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BUCKET = "https://gnss-ro-data.s3.amazonaws.com/"
COAST = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_110m_land.geojson"
MISSIONS = list(CONFIG["missions"])
START, DAYS = datetime.datetime(*CONFIG["start"]), CONFIG["days"]
GPS = datetime.datetime(
    1980, 1, 6
)  # the clock of the files starts here, and `seconds since` means UTC in them
LEVEL = CONFIG["level"]  # Pa


def get(address, tries=5):
    for left in range(tries)[::-1]:
        try:
            with urllib.request.urlopen(address, timeout=60) as reply:
                return reply.read()
        except (OSError, http.client.HTTPException):
            if not left:
                raise


def listed(job):
    """The files of one mission on one day."""
    mission, day = job
    names, more = [], ""
    while True:
        page = get(
            f"{BUCKET}?list-type=2&prefix=contributed/v2.0/gnssro_{mission}_ucar_l2b/{day:%Y/%m/%d}/{more}"
        ).decode()
        names += re.findall(r"<Key>([^<]*)</Key>", page)
        token = re.search(r"<NextContinuationToken>([^<]*)", page)
        if not token:
            return names
        more = "&continuation-token=" + urllib.parse.quote(token[1], safe="")


def profile(name):
    """Mission, hour, latitude, longitude and temperature at 10 hPa, or None if the profile does not reach it."""
    with h5py.File(io.BytesIO(get(BUCKET + name)), "r") as file:
        pressure, kelvin = (
            file["pressure"][()].astype(float),
            file["temperature"][()].astype(float),
        )
        good = (pressure > 0) & (kelvin > 0)
        pressure, kelvin = pressure[good], kelvin[good]
        if good.sum() < 10 or not pressure.min() < LEVEL < pressure.max():
            return None
        order = np.argsort(pressure)
        level = np.interp(np.log(LEVEL), np.log(pressure[order]), kelvin[order])
        when = GPS + datetime.timedelta(seconds=float(file["time"][()]))
        mission = MISSIONS.index(name.split("gnssro_")[1].split("_")[0])
        place = (
            float(file["reference_latitude"][()]),
            float(file["reference_longitude"][()]),
        )
        return mission, (when - START).total_seconds() / 3600, *place, level


def many(names):
    with ThreadPoolExecutor(24) as pool:
        return [row for row in pool.map(profile, names) if row]


def strange(lat, lon, hour, kelvin):
    """More than six typical deviations (at least 6 × 1.5 K) from the median of the 20 closest, 1,000 km being a day."""
    p, q = np.radians(lat), np.radians(lon)
    where = 6.371 * np.stack(
        [np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)], axis=1
    )
    where = np.concatenate([where, hour[:, None] / 24], axis=1)
    near = kelvin[cKDTree(where).query(where, 21, workers=-1)[1][:, 1:]]
    middle = np.median(near, axis=1)
    spread = 1.4826 * np.median(np.abs(near - middle[:, None]), axis=1)
    return np.abs(kelvin - middle) > 6 * np.maximum(spread, 1.5)


def coast():
    rings = [
        f["geometry"]["coordinates"][0] for f in json.loads(get(COAST))["features"]
    ]
    return [np.round(ring, 1).ravel().tolist() for ring in rings if len(ring) > 8]


if __name__ == "__main__":
    jobs = [
        (mission, START + datetime.timedelta(days=d))
        for d in range(DAYS)
        for mission in MISSIONS
    ]
    with ThreadPoolExecutor(32) as pool:
        names = sorted(name for part in pool.map(listed, jobs) for name in part)
    print(len(names), "files", flush=True)
    parts, rows = [names[i : i + 1000] for i in range(0, len(names), 1000)], []
    with ProcessPoolExecutor() as pool:
        for done, part in enumerate(pool.map(many, parts), 1):
            rows += part
            print(done, "of", len(parts), len(rows), flush=True)
    mission, hour, lat, lon, kelvin = np.array(rows).T
    order = np.argsort(hour, kind="stable")
    mission, hour, lat, lon, kelvin = (
        part[order] for part in (mission, hour, lat, lon, kelvin)
    )
    folder = Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / "warming.npz", missions=MISSIONS, mission=mission.astype(np.int8), hour=hour.astype(np.float32),
        lat=lat.astype(np.float32), lon=lon.astype(np.float32), kelvin=kelvin.astype(np.float32),
        strange=strange(lat, lon, hour, kelvin),
    )  # fmt: skip
    (folder / "land.json").write_text(json.dumps(coast(), separators=(",", ":")) + "\n")
