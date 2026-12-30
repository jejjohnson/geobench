"""Download the readings of the page on the FFT solve. No account is needed; it takes about five minutes.

    pixi run python reports/gp-periodic-grid/fetch_data.py FOLDER

FOLDER keeps the daily files (about 280 MB, not tracked). Everything is Copernicus Marine's along-track sea
level (SEALEVEL_GLO_PHY_L3_MY_008_062), June to August 2022. Two files come out:

- `data/runs.npz`: every stretch of at least 1,000 seconds in which Sentinel-6 missed no reading,
- `data/crossings.csv`: where one of five other satellites crossed such a stretch within a day.
"""

import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from model import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
FOLDER = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/{}/"
MONTHS = ["2022/06", "2022/07", "2022/08"]
OTHERS = list(CONFIG["others"])
SHORTEST = CONFIG["shortest"]  # readings in a row
COLUMNS = [
    "time",
    "latitude",
    "longitude",
    "sla_unfiltered",
    "sla_filtered",
    "track",
    "cycle",
]


def download(satellite, folder):
    keys = []
    for month in MONTHS:
        listing = f"{STORE}?list-type=2&prefix={FOLDER.format(satellite, month)}"
        keys += re.findall(
            "<Key>(.*?)</Key>", urllib.request.urlopen(listing).read().decode()
        )

    def one(key):
        file = folder / Path(key).name
        if not file.exists():
            file.write_bytes(
                urllib.request.urlopen(f"{STORE}/{key}", timeout=120).read()
            )
        return file

    with ThreadPoolExecutor(8) as pool:
        files = sorted(pool.map(one, keys))
    days = []
    for file in files:  # one at a time: netCDF4 does not like threads
        with netCDF4.Dataset(file) as day:
            days.append(
                np.stack(
                    [np.ma.filled(day[c][:].astype(float), np.nan) for c in COLUMNS],
                    axis=1,
                )
            )
    table = np.concatenate(days)
    table = table[np.argsort(table[:, 0], kind="stable")]
    table[:, 3:5] *= 100  # cm
    return table


def complete_runs(table):
    """The stretches without a missing second, longest first."""
    seconds = np.diff(table[:, 0]) * 86400
    breaks = np.flatnonzero((seconds > 1.5) | (np.diff(table[:, 5]) != 0)) + 1
    pieces = [p for p in np.split(table, breaks) if len(p) >= SHORTEST]
    return sorted(pieces, key=len, reverse=True)


def crossings(run, other):
    """Where the other satellite crossed the run: (index in the run, hours later, latitude, its nearest reading)."""
    start, stop = np.searchsorted(other[:, 0], [run[0, 0] - 1, run[-1, 0] + 1])
    near = other[start:stop]
    order = 1 if run[-1, 1] > run[0, 1] else -1
    here = np.interp(
        order * near[:, 1], order * run[:, 1], np.unwrap(run[:, 2], period=360)
    )
    inside = (near[:, 1] > run[:, 1].min()) & (near[:, 1] < run[:, 1].max())
    side = (near[:, 2] - here + 180) % 360 - 180  # degrees east of our track
    k = np.flatnonzero(
        (np.sign(side[1:]) != np.sign(side[:-1]))
        & (np.abs(side[1:]) < 1)
        & (np.abs(side[:-1]) < 1)
        & inside[1:]
        & inside[:-1]
        & (np.diff(near[:, 0]) * 86400 < 1.5)
    )
    k += np.abs(side[k + 1]) < np.abs(
        side[k]
    )  # the reading that is closer to our track
    index = np.round(
        np.interp(order * near[k, 1], order * run[:, 1], np.arange(len(run)))
    ).astype(int)
    hours = 24 * (near[k, 0] - run[index, 0])
    keep = np.abs(hours) < 24
    return np.stack([index, hours, near[k, 1], near[k, 3]], axis=1)[keep]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    (HERE / "data").mkdir(exist_ok=True)
    table = download("s6a-lr", folder)
    runs = complete_runs(table)
    passes = len(np.unique(table[:, 6] * 1000 + table[:, 5]))
    visits = table[
        (table[:, 5] == runs[0][0, 5]) & (table[:, 1] < 52.4) & (table[:, 1] > -66.1)
    ]
    missing = []
    for cycle in np.unique(visits[:, 6]):
        seconds = np.diff(visits[visits[:, 6] == cycle, 0]) * 86400 / 1.07858
        missing.append(int(np.round((seconds - 1)[seconds > 1.5].sum())))
    print(
        len(runs),
        "runs of",
        passes,
        "passes;",
        sum(map(len, runs)),
        "readings; missing on each visit",
        missing,
    )
    np.savez_compressed(
        HERE / "data/runs.npz",
        length=np.array([len(r) for r in runs]),
        track=np.array([int(r[0, 5]) for r in runs]),
        cycle=np.array([int(r[0, 6]) for r in runs]),
        day=np.array([r[0, 0] for r in runs]),
        latitude=np.concatenate([r[:, 1] for r in runs]).astype("float32"),
        longitude=np.concatenate([r[:, 2] for r in runs]).astype("float32"),
        raw=np.concatenate([r[:, 3] for r in runs]).astype("float32"),
        archive=np.concatenate([r[:, 4] for r in runs]).astype("float32"),
    )
    rows = []
    for name in OTHERS:
        other = download(name, folder)
        for i, run in enumerate(runs):
            found = crossings(run, other)
            rows += [(name, i, int(r[0]), *np.round(r[1:], 3)) for r in found]
        print(name, len(rows))
    columns = ["satellite", "run", "index", "hours", "latitude", "height"]
    pd.DataFrame(rows, columns=columns).to_csv(HERE / "data/crossings.csv", index=False)
