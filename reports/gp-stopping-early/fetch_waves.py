"""How `data/` was made: wave heights along the tracks of the altimeters, from Copernicus Marine, without an account.

    python fetch_waves.py

Product WAVE_GLO_PHY_SWH_L3_NRT_014_001, variable VAVH (filtered significant wave height, m), one reading a second.
For each day below, the 24 hours before noon UTC, 40 to 62° N and 40 to 0° W. The days follow a rule that does not look
at the waves: noon on the 16th of each of twelve months to fit the settings, noon on the 2nd of the month after to test
them. The last of these is 2 November 2023, the storm of the page. Writes `data/waves.npz`, one row a reading,
and `data/land.npz`, the height of the ground every half degree (ETOPO, from CoastWatch's ERDDAP server), which only
tells land from sea.
"""

import csv
import io
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-05"
PRODUCT = "native/WAVE_GLO_PHY_SWH_L3_NRT_014_001/"
# every altimeter of the product in those months
SATELLITES = CONFIG["satellites"]
NAMES = {"s6a": "s6a_lr"}  # in the names of the files
MONTHS = np.arange(*CONFIG["months"], dtype="datetime64[M]")
TEST = MONTHS.astype("datetime64[D]") + np.timedelta64(1, "D")
FIT = (MONTHS - np.timedelta64(1, "M")).astype("datetime64[D]") + np.timedelta64(
    15, "D"
)
GROUND = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv0?altitude%5B(40.25):30:(61.75)%5D%5B(-39.75):30:(-0.25)%5D"
EPOCH = np.datetime64("2000-01-01T00")


def read(address):
    for _ in range(4):
        try:
            with urllib.request.urlopen(address, timeout=60) as answer:
                return answer.read()
        except OSError as error:
            last = error
    raise last


def keys(day, satellite):
    """The three-hour files of the 24 hours before noon."""
    found = []
    for start in day.astype("datetime64[h]") + np.arange(-12, 12, 3).astype(
        "timedelta64[h]"
    ):
        year, month, date, hour = str(start).replace("T", "-").split("-")
        folder = f"{PRODUCT}cmems_obs-wave_glo_phy-swh_nrt_{satellite}-l3_PT1S_202211/{year}/{month}/"
        name = f"{folder}global_vavh_l3_rt_{NAMES.get(satellite, satellite)}_{year}{month}{date}T{hour}0000_"
        listing = read(f"{STORE}?list-type=2&prefix={name}").decode()
        found += re.findall(r"<Key>(.*?)</Key>", listing)[:1]
    return found


def table(raw, day):
    """Hours before noon, latitude, longitude, wave height; (reading, 4), inside the box only."""
    with netCDF4.Dataset("memory", memory=raw) as nc:
        columns = [
            np.ma.filled(nc[name][:].astype(float), np.nan)
            for name in ("time", "latitude", "longitude", "VAVH")
        ]
    noon = (day.astype("datetime64[h]") - EPOCH).astype(float) + 12
    hour, lat, lon, height = (
        columns[0] / 3600 - noon,
        columns[1],
        (columns[2] + 180) % 360 - 180,
        columns[3],
    )
    inside = (
        (hour > -24)
        & (hour <= 0)
        & (lat > 40)
        & (lat < 62)
        & (lon > -40)
        & (lon < 0)
        & np.isfinite(height)
    )
    return np.stack([hour, lat, lon, height], axis=1)[inside]


if __name__ == "__main__":
    days = np.sort(np.concatenate([FIT, TEST]))
    wanted = [(d, s) for d in range(len(days)) for s in range(len(SATELLITES))]
    with ThreadPoolExecutor(24) as pool:
        files = [
            (d, s, key)
            for (d, s), some in zip(
                wanted,
                pool.map(lambda w: keys(days[w[0]], SATELLITES[w[1]]), wanted),
                strict=True,
            )
            for key in some
        ]
        raws = list(pool.map(lambda f: read(f"{STORE}/{f[2]}"), files))
    # netCDF4 is not safe with threads, so one file after the other here
    tables = [table(raw, days[d]) for (d, _, _), raw in zip(files, raws, strict=True)]
    rows = np.concatenate(tables)
    many = [len(t) for t in tables]
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/waves.npz",
        days=days.astype(str), satellites=np.array(SATELLITES),
        day=np.repeat([d for d, _, _ in files], many).astype(np.int8), satellite=np.repeat([s for _, s, _ in files], many).astype(np.int8),
        **{name: column.astype(np.float32) for name, column in zip(("hour", "lat", "lon", "height"), rows.T, strict=True)},
    )  # fmt: skip
    ground = np.array(list(csv.reader(io.StringIO(read(GROUND).decode()))), float)
    np.savez_compressed(HERE / "data/land.npz", height=ground[:, 2].astype(np.int16))
    print(len(files), "files,", len(rows), "readings")
