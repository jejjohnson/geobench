"""TROPOMI around the well of 35.2, a few months before its leak to a few months after.
Not a stage: it reads some 70 GB in half an hour and keeps the readings near the well,
which `data.dvc` holds."""

import io
import re
import urllib.parse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
START = re.compile(r"_(\d{8}T\d{4})\d\d_\d{8}T\d{6}_(\d{5})_")


def files(day):
    """The orbits of a day that can see the well, each in its newest version."""
    folder = CONFIG["folder"] + str(day).replace("-", "/") + "/"
    ask = urllib.parse.urlencode({"list-type": 2, "prefix": folder})
    page = download(f"{CONFIG['bucket']}?{ask}").decode()
    found = {}
    for key in sorted(re.findall(r"<Key>([^<]+\.nc)</Key>", page)):
        begins, orbit = START.search(key).groups()
        if CONFIG["starts"][0] <= begins[-4:] <= CONFIG["starts"][1]:
            found[orbit] = key
    return list(found.values())


def near(day):
    """The readings of a day within a square around the well."""
    rows, (lat0, lon0) = [], CONFIG["at"]
    for key in files(day):
        with h5py.File(io.BytesIO(download(CONFIG["bucket"] + key))) as f:
            lat, lon = (f[f"PRODUCT/{n}"][0] for n in ("latitude", "longitude"))
            quality = f["PRODUCT/qa_value"][0]
            at = np.nonzero(
                (np.abs(lat - lat0) < CONFIG["wide"])
                & (np.abs(lon - lon0) < CONFIG["wide"])
                & (quality >= CONFIG["least"])
            )
            if not len(at[0]):
                continue
            read = {n: f[where][0][at] for n, where in CONFIG["fields"].items()}
            seconds = f["PRODUCT/delta_time"][0]
            seconds = seconds[at] if seconds.ndim == 2 else seconds[at[0]]
            since = np.datetime64("2010-01-01", "ms") + 1000 * int(f["PRODUCT/time"][0])
        when = since + seconds.astype("int64")
        rows.append(
            np.column_stack(
                [when.astype("int64") / 6e4, lat[at], lon[at], quality[at], at[1]]
                + list(read.values())
            )
        )
    return np.concatenate(rows) if rows else np.zeros((0, 5 + len(CONFIG["fields"])))


if __name__ == "__main__":
    days = np.arange(*CONFIG["days"], dtype="datetime64[D]")
    with ProcessPoolExecutor(CONFIG["at_once"]) as pool:
        table = np.concatenate(list(pool.map(near, days)))
    table = table[table[:, 5] < 1e5]  # a hole is 9.97e36
    names = ["minute", "latitude", "longitude", "quality", "column", *CONFIG["fields"]]
    kinds = dict(minute="i8", latitude="f8", longitude="f8", column="i2")
    np.savez_compressed(
        HERE / "data/wide.npz",
        **{n: table[:, i].astype(kinds.get(n, "f4")) for i, n in enumerate(names)},
    )
