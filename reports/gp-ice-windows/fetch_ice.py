"""Download the readings: `pixi run python fetch_ice.py`. Writes `data/nine_days.npz` and `data/satellites.npz`.

Both come from Zenodo record 13218449 (Gregory et al., 2024), radar freeboard from CryoSat-2, Sentinel-3A and
Sentinel-3B. The published 5 km means don't say which satellite made a reading, so the second file is made again from
the raw heights, which do. That file has 4.2 GB and is sorted by satellite and day, so we only read the parts we need.
With the filter −35 to 65 cm they hold 98.3 % of the published cells of 1 March, and 99.95 % of those agree to 0.2 mm.
"""

import io
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from model import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RECORD = "https://zenodo.org/api/records/13218449/files"
MEANS, RAW = (
    f"{RECORD}/GPOD_5km_binned_freeboard_2018-2019.csv/content",
    f"{RECORD}/GPOD_elevation_2018-2019.csv/content",
)
COLUMNS = "x y t lon lat date elevation interpSLA class SAT track".split()
PERIODS = CONFIG["periods"]  # days since 1970: 15 Dec, 15 Jan, 8 Feb, 1 Mar, 1 Apr
DAYS, CELL = CONFIG["days"], CONFIG["cell"]  # days on both sides, and km
LOWEST, HIGHEST = CONFIG["lowest"], CONFIG["highest"]  # m
# where some days start in the file: gigabytes, and days since 1970
MARKS = CONFIG["marks"]


def part(first, last):
    """These bytes of the raw file, going on where a transfer was cut."""
    got = b""
    while len(got) < last - first + 1:
        more = subprocess.run(
            ["curl", "-sSfL", "--retry", "4", "-r", f"{first + len(got)}-{last}", RAW],
            capture_output=True,
            check=True,
        ).stdout
        if not more:
            break
        got += more
    return got


def nine_days(job):
    """The raw readings over ice floes of one satellite in one period."""
    satellite, middle = job
    at, day = np.array(MARKS[satellite]).T
    start, end = np.interp([middle - DAYS, middle + DAYS + 1], day, at)
    for margin in (0.022, 0.05, 0.08, 0.11):  # GB
        first = int(max(start - margin, 0) * 1e9)
        raw = part(first, int((end + margin) * 1e9))
        rows = pd.read_csv(
            io.BytesIO(raw[raw.index(b"\n") + 1 : raw.rindex(b"\n") + 1]), names=COLUMNS
        )
        rows = rows[rows.SAT == satellite]
        if (
            first == 0 or rows.t.min() < middle - DAYS
        ) and rows.t.max() > middle + DAYS:
            break
    else:
        raise RuntimeError(f"{job}: the days are not where the marks say")
    rows = rows[(np.abs(rows.t - middle) <= DAYS) & (rows["class"] == "floe")]
    return rows.assign(period=middle, height=rows.elevation - rows.interpSLA)


def satellites():
    with ThreadPoolExecutor(5) as pool:
        rows = pd.concat(pool.map(nine_days, [(s, p) for p in PERIODS for s in MARKS]))
    rows = rows[(rows.height >= LOWEST) & (rows.height <= HIGHEST)]
    rows = rows.assign(
        i=np.floor(rows.x / 1000 / CELL).astype(int),
        j=np.floor(rows.y / 1000 / CELL).astype(int),
    )
    cells = (
        rows.groupby(["period", "SAT", "t", "i", "j"])
        .height.agg(["mean", "size"])
        .reset_index()
    )
    return dict(
        period=cells.period.to_numpy("i4"), satellite=cells.SAT.map({s: k for k, s in enumerate(MARKS)}).to_numpy("i1"),
        x=((cells.i + 0.5) * CELL).to_numpy("f4"), y=((cells.j + 0.5) * CELL).to_numpy("f4"), day=(cells.t - cells.period).to_numpy("i1"),
        cm=(100 * cells["mean"]).to_numpy("f4").round(3), count=cells["size"].to_numpy("i2"),
    )  # fmt: skip


def published():
    raw = subprocess.run(
        ["curl", "-sSfL", "--retry", "4", MEANS], capture_output=True, check=True
    ).stdout
    rows = pd.read_csv(io.BytesIO(raw))
    rows = rows[np.abs(rows.t - PERIODS[3]) <= DAYS]
    return dict(
        x=(rows.x / 1000).to_numpy("f4"),
        y=(rows.y / 1000).to_numpy("f4"),
        day=(rows.t - PERIODS[3]).to_numpy("i1"),
        cm=(100 * rows.freeboard).to_numpy("f4"),
    )


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/nine_days.npz", **published())
    np.savez_compressed(HERE / "data/satellites.npz", **satellites())
