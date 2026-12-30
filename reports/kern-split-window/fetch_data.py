"""The sea as a satellite sees it in five infrared channels, next to the thermometer of a drifting buoy in the same pixel in the same hour.
Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,numcodecs,pyyaml python fetch_data.py

1. The drifters of the Global Drifter Program, one position and temperature every hour (version 2.01.1, NOAA's open data on
   Amazon, a zarr store). We read only the pieces with drifters that were at sea in 2021.
2. GOES-16 over the Americas and the Atlantic, whole disk, on the 15th of each month of 2021 at 3, 9, 15 and 21 UTC: brightness temperatures
   at 3.9, 8.4, 10.3, 11.2 and 12.3 micrometres, the cloud mask,
   and the sea temperature that the agency makes from them, with its quality flag. About 200 MB for each time, read and thrown away.

None of them needs a login.
"""

import http.client
import json
import re
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
from geometry import places

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
DRIFTERS = "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/latest/gdp-v2.01.1.zarr/"
GOES = "https://noaa-goes16.s3.amazonaws.com/"
TIMES = [
    datetime(2021, month, CONFIG["day"], hour, tzinfo=UTC)
    for month in range(1, 13)
    for hour in CONFIG["hours"]
]
BANDS = CONFIG["bands"]  # 3.9, 8.4, 10.3, 11.2 and 12.3 micrometres
PICTURE = datetime(
    *CONFIG["picture"], tzinfo=UTC
)  # the hour of the picture on the page
THIN = CONFIG["thin"]  # and one pixel of so many
FARTHEST = CONFIG["farthest"]  # degrees, how slanted the satellite may look


def get(link):
    for tries in range(4):
        try:
            return urllib.request.urlopen(link, timeout=120).read()
        except (OSError, http.client.HTTPException):
            if tries == 3:
                raise


def drifters():
    """For each time the drifters that measured then: number, latitude, longitude, temperature in °C, its standard error, and the quality flag."""
    about = json.loads(get(DRIFTERS + ".zmetadata"))["metadata"]

    def piece(name, k):
        a = about[f"{name}/.zarray"]
        return np.frombuffer(
            numcodecs.get_codec(a["compressor"]).decode(get(f"{DRIFTERS}{name}/{k}")),
            a["dtype"],
        )

    rows, start, end, names = (
        piece(n, 0) for n in ("rowsize", "start_date", "end_date", "id")
    )
    when = np.array([t.timestamp() for t in TIMES])
    first = np.r_[0, np.cumsum(rows.astype(np.int64))]
    alive = np.flatnonzero(~(start > when[-1]) & ~(end < when[0]))
    size, small = (
        about["time/.zarray"]["chunks"][0],
        about["flg_sst/.zarray"]["chunks"][0],
    )
    pieces = sorted(
        {
            k
            for d in alive
            for k in range(first[d] // size, (first[d + 1] - 1) // size + 1)
        }
    )
    print(len(alive), "drifters in", len(pieces), "pieces", flush=True)

    def part(k):
        hour = piece("time", k)
        here = np.flatnonzero(np.isin(np.round(hour), when))
        if not len(here):
            return []
        at = here + k * size
        flag = np.array(
            [
                piece("flg_sst", q)[: about["flg_sst/.zarray"]["shape"][0]]
                for q in {i // small for i in at}
            ],
            dtype=object,
        )
        flag = dict(zip({i // small for i in at}, flag, strict=True))
        lat, lon, warm, error = (
            piece(n, k)[here] for n in ("lat", "lon", "sst", "err_sst")
        )
        who = names[np.searchsorted(first, at, "right") - 1]
        return list(
            zip(
                np.round(hour[here]),
                who,
                lat,
                lon,
                warm - 273.15,
                error,
                [flag[i // small][i % small] for i in at],
                strict=True,
            )
        )

    with ThreadPoolExecutor(6) as pool:
        table = np.array([r for p in pool.map(part, pieces) for r in p], float)
    return [table[table[:, 0] == t, 1:] for t in when]


def scene(job):
    """The 3 x 3 pixels around each drifter in all bands, and the cloud mask (0 clear, 1 cloudy). And the agency's temperature and its flag (0 good) in the middle pixel."""
    time, table = job
    kept = HERE / f"downloads/{time:%Y%m%d%H}.npz"
    if kept.exists():
        with np.load(kept) as d:
            return d["table"], d["seen"]
    folder = f"{time:%Y/%j/%H}/"
    lat, lon = table[:, 1], (table[:, 2] + 180) % 360 - 180
    out = np.full((len(table), 9, len(BANDS) + 3), np.nan, np.float32)
    products = [(f"CMIPF/{folder}OR_ABI-L2-CMIPF-M6C{b:02d}_", "CMI") for b in BANDS]
    products += [
        (f"ACMF/{folder}OR_ABI-L2-ACMF-M6_", "BCM"),
        (f"SSTF/{folder}OR_ABI-L2-SSTF-M6_", "SST"),
        (f"SSTF/{folder}OR_ABI-L2-SSTF-M6_", "DQF"),
    ]
    for k, (name, variable) in enumerate(products):
        found = re.findall(
            "<Key>([^<]*)",
            get(f"{GOES}?list-type=2&max-keys=1&prefix=ABI-L2-{name}").decode(),
        )
        with tempfile.NamedTemporaryFile(suffix=".nc") as file:
            file.write(get(GOES + found[0]))
            file.flush()
            with netCDF4.Dataset(file.name) as nc:
                row, column, slant = places(nc, lat, lon)
                picture = nc[variable]
                high, wide = picture.shape
                values = np.ma.filled(picture[:].astype(np.float32), np.nan)
                seen = (
                    (slant < FARTHEST)
                    & (row > 0)
                    & (row < high - 1)
                    & (column > 0)
                    & (column < wide - 1)
                )
                for q in np.flatnonzero(seen):
                    i, j = int(row[q]), int(column[q])
                    out[q, :, k] = values[i - 1 : i + 2, j - 1 : j + 2].ravel()
    out[..., [*range(len(BANDS)), -2]] -= 273.15
    keep = np.isfinite(out[:, 4]).all(1) & np.isfinite(table[:, 3])
    print(
        f"{time:%Y-%m-%d %H}",
        keep.sum(),
        "drifters,",
        int((out[keep, 4, -1] == 0).sum()),
        "under a clear sky",
        flush=True,
    )
    table, seen = (
        np.c_[
            np.full(keep.sum(), time.timestamp()),
            table[keep],
            slant[keep],
            out[keep, 4, -2:],
        ],
        out[keep, :, :-2],
    )
    np.savez_compressed(kept, table=table, seen=seen)
    return table, seen


def picture(lat, lon):
    """The whole disk at 11.2 micrometres, thinned out, and the row and the column of each place in it."""
    prefix = f"ABI-L2-CMIPF/{PICTURE:%Y/%j/%H}/OR_ABI-L2-CMIPF-M6C14_"
    found = re.findall(
        "<Key>([^<]*)", get(f"{GOES}?list-type=2&max-keys=1&prefix={prefix}").decode()
    )
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(get(GOES + found[0]))
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            row, column, _ = places(nc, lat, (lon + 180) % 360 - 180)
            values = (
                np.ma.filled(nc["CMI"][:].astype(np.float32), np.nan)[
                    THIN // 2 :: THIN, THIN // 2 :: THIN
                ]
                - 273.15
            )
    return dict(picture=values.astype(np.float32), row=row / THIN, column=column / THIN)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "downloads").mkdir(exist_ok=True)
    jobs = list(zip(TIMES, drifters(), strict=True))
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(scene, jobs))
    table, seen = (np.concatenate(p) for p in zip(*parts, strict=True))
    names = (
        "time",
        "drifter",
        "lat",
        "lon",
        "sea",
        "error",
        "flag",
        "slant",
        "product",
        "quality",
    )
    np.savez_compressed(
        HERE / "data/pairs.npz",
        **dict(zip(names, table.T, strict=True)),
        pixels=seen,
        bands=np.array([3.9, 8.4, 10.3, 11.2, 12.3]),
    )
    then = table[:, 0] == PICTURE.timestamp()
    np.savez_compressed(
        HERE / "data/picture.npz", **picture(table[then, 2], table[then, 3])
    )
    print(table.shape, seen.shape)
