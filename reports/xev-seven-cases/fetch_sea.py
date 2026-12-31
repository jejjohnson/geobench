"""The surface temperature of the Mediterranean, day by day, cut out of NOAA's maps of the globe (OISST 2.1, 25 GB, not kept). Writes `data/sea.npz`.

Not a stage: `data.dvc` holds what it wrote.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


def inside(lat, lon):
    """The cells of the box that are part of the Mediterranean, land included."""
    (south, north), (west, east) = (
        CONFIG["box"][k] for k in ("latitude", "longitude")
    )
    kept = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
    for south, north, west, east in CONFIG["not"]:
        kept &= ~((lat >= south) & (lat <= north) & (lon >= west) & (lon <= east))
    return kept


def file(day):
    """The file of a day, asked for again if the answer breaks off."""
    y, m, d = str(day).split("-")
    for left in reversed(range(CONFIG["tries"])):
        try:
            return download(f"{CONFIG['days']}/{y}{m}/oisst-avhrr-v02r01.{y}{m}{d}.nc")
        except IncompleteRead:
            if not left:
                raise


def one(day):
    """The temperature of a day in the box, in hundredths of a degree, and the places."""
    raw = file(day)
    with h5py.File(BytesIO(raw)) as f:
        lat, lon = f["lat"][:], (f["lon"][:] + 180) % 360 - 180
        kept = inside(*np.meshgrid(lat, lon, indexing="ij"))
        rows = np.flatnonzero(kept.any(1))
        maps = f["sst"][0, 0, rows[0] : rows[-1] + 1]
        kept = kept[rows[0] : rows[-1] + 1]
        i, j = np.nonzero(kept & (maps > f["sst"].attrs["_FillValue"][0]))
        return maps[i, j], lat[rows[0] + i], lon[j]


def many(days):
    with ThreadPoolExecutor(CONFIG["threads"]) as pool:
        out = list(pool.map(one, days))
    print(days[0], "to", days[-1], flush=True)
    if any(len(o[0]) != len(out[0][0]) for o in out):
        raise ValueError("the sea changed its shape")
    return np.stack([o[0] for o in out]), *out[0][1:]


if __name__ == "__main__":
    first, last = (np.datetime64(CONFIG[k]) for k in ("first", "last"))
    days = np.arange(first, last + 1)
    parts = np.array_split(days, len(days) // 200)
    with ProcessPoolExecutor(CONFIG["processes"]) as pool:
        out = list(pool.map(many, parts))
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/sea.npz",
        day=days,
        sst=np.concatenate([o[0] for o in out]).astype("i2"),
        latitude=out[0][1],
        longitude=out[0][2],
    )
