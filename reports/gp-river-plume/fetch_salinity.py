"""Salinity of the Amazon plume from SMOS, one row per cell and pass. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python fetch_salinity.py

The daily files (CATDS L3 2Q, one for ascending and one for descending passes, cells of 25 km) are in Copernicus
Marine's public bucket, without a login. About 3.6 GB go through memory, and only the box of the page is kept: the
summer of 2024, and six more windows of nine days in the same year. The coast is Natural Earth's, at 1:50 million.
"""

import datetime as dt
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
BUCKET = "https://s3.waw3-1.cloudferro.com/mdl-native-12/"
FOLDER = "native/MULTIOBS_GLO_PHY_SSS_L3_MYNRT_015_014/cmems_obs-mob_glo_phy-sss_mynrt_smos-{way}_P1D_202411/2024/"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
START = dt.date(*CONFIG["start"])
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
SEASON = (dt.date(*CONFIG["season"]), CONFIG["season_days"])
WINDOWS = tuple(dt.date(2024, month, day) for month, day in CONFIG["windows"])


def wanted():
    """The days to read, as a set of `YYYYMMDD`."""
    spans = [SEASON, *((day, 9) for day in WINDOWS)]
    # a pass around midnight can be in the file of the day before or after
    return {
        f"{first + dt.timedelta(days=k):%Y%m%d}"
        for first, count in spans
        for k in range(-1, count + 1)
    }


def names(way):
    """The keys of all files of 2024 with one direction."""
    url = f"{BUCKET}?list-type=2&prefix={FOLDER.format(way=way)}"
    return re.findall(r"<Key>(.*?)</Key>", urllib.request.urlopen(url).read().decode())


def read(key):
    """One row per good cell of the box: lon, lat, day of 2024, salinity, its claimed error, ascending, row, column."""
    raw = urllib.request.urlopen(
        urllib.request.Request(BUCKET + key), timeout=120
    ).read()
    with h5py.File(io.BytesIO(raw)) as file:
        lat, lon = file["lat"][:], file["lon"][:]
        rows, columns = (
            np.flatnonzero((lat > SOUTH) & (lat < NORTH)),
            np.flatnonzero((lon > WEST) & (lon < EAST)),
        )

        def cut(name):
            field = file[name]
            values = field[0, rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
            scale, shift = (
                float(np.ravel(field.attrs.get(word, plain))[0])
                for word, plain in (("scale_factor", 1.0), ("add_offset", 0.0))
            )
            return np.where(
                values == field.attrs["_FillValue"], np.nan, values * scale + shift
            )

        salinity, claimed, moment, flag = map(
            cut,
            (
                "Sea_Surface_Salinity",
                "Sea_Surface_Salinity_Error",
                "Mean_Acq_Time",
                "Sea_Surface_Salinity_QC",
            ),
        )
    i, j = np.nonzero(np.isfinite(salinity) & np.isfinite(moment) & (flag == 0))
    since = moment[i, j] - (START - dt.date(2000, 1, 1)).days
    up = np.full(len(i), "smos-asc" in key)
    return np.stack(
        [
            lon[columns[j]],
            lat[rows[i]],
            since,
            salinity[i, j],
            claimed[i, j],
            up,
            rows[i],
            columns[j],
        ],
        1,
    )


def coast():
    """The coastline in and just around the box: pieces of lon, lat in turn."""
    pieces = []
    for feature in json.load(urllib.request.urlopen(LAND))["features"]:
        shape = feature["geometry"]
        for part in (
            [shape["coordinates"]]
            if shape["type"] == "Polygon"
            else shape["coordinates"]
        ):
            line = np.array(part[0])
            near = (abs(line[:, 0] - (WEST + EAST) / 2) < (EAST - WEST) / 2 + 2) & (
                abs(line[:, 1] - (SOUTH + NORTH) / 2) < (NORTH - SOUTH) / 2 + 2
            )
            rows = np.flatnonzero(near)
            pieces += [
                line[run].round(2).ravel().tolist()
                for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
                if len(run) > 1
            ]
    return pieces


if __name__ == "__main__":
    days = wanted()
    keys = [
        key
        for way in ("asc", "des")
        for key in names(way)
        if re.search(r"_(\d{8})T", key)[1] in days
    ]
    with ThreadPoolExecutor(8) as pool:
        table = np.concatenate(list(pool.map(read, keys)))
    table = table[np.lexsort((table[:, 7], table[:, 6], table[:, 2]))]
    kinds = dict(
        lon="f4",
        lat="f4",
        day="f8",
        salinity="f4",
        claimed="f4",
        up="?",
        row="i2",
        column="i2",
    )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/salinity.npz",
        **{
            name: table[:, k].astype(kind)
            for k, (name, kind) in enumerate(kinds.items())
        },
    )
    (HERE / "data/land.json").write_text(json.dumps(coast(), separators=(",", ":")))
    print(
        len(keys),
        "files,",
        len(table),
        "readings,",
        (HERE / "data/salinity.npz").stat().st_size,
        "bytes",
    )
