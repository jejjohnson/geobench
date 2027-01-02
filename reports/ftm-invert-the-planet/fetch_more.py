"""The data of the chapter that chapter 32 didn't have: where the wetlands have water,
another group's inversion, and single pixels of the satellite. Isn't a stage. Run as

    uv run python fetch_more.py <water | others | pixels> ...
"""

import datetime
import io
import re
import sys
import zipfile

import netCDF4
import numpy as np
from world import HERE, LAT

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def onto_boxes(lat, lon, field):
    """Sums of `field` (..., lat, lon) over our boxes   (..., 46, 72). Each cell counts
    as two halves, west and east, since our walls cut cells of one degree in two."""
    row = np.searchsorted(LAT, lat, "right") - 1
    lon = lon[:, None] + (lon[1] - lon[0]) * np.array([-0.25, 0.25])
    column = np.floor((lon.ravel() + 182.5) / 5).astype(int) % 72
    key = (row[:, None] * 72 + column).ravel()
    flat = np.repeat(field / 2, 2, -1).reshape(-1, key.size)
    return np.stack([np.bincount(key, f, 3312) for f in flat]).reshape(
        *field.shape[:-2], 46, 72
    )


def cells(lat, lon):
    """The area of each cell of an even grid   [m2], (lat, lon)."""
    half = np.deg2rad(abs(lat[1] - lat[0])) / 2
    tall = np.sin(np.deg2rad(lat) + half) - np.sin(np.deg2rad(lat) - half)
    return 6371e3**2 * np.deg2rad(lon[1] - lon[0]) * tall[:, None] * np.ones(len(lon))


def water():
    """The wet area of each box and month   [m2]."""
    c = CONFIG["water"]
    file = zipfile.ZipFile(io.BytesIO(download(c["url"]))).read(c["file"])
    file = netCDF4.Dataset("water", memory=file)
    first = datetime.date.fromisoformat(c["since"])
    years = [
        (first + datetime.timedelta(float(t))).year for t in file["time"][:].tolist()
    ]
    here = np.flatnonzero(np.array(years) == c["year"])
    lat, lon = (np.asarray(file[k][:], float) for k in ("lat", "lon"))
    share = np.ma.filled(file["Fw"][here[0] : here[-1] + 1].astype(float), 0)
    share = np.clip(np.nan_to_num(share), 0, 1)
    area = onto_boxes(lat, lon, share * cells(lat, lon))
    np.savez_compressed(HERE / "data/water.npz", area=area.astype(np.float32))


def others():
    """What another group's inversion of flasks says   [kg in a month]: wetlands and
    soils, people, and everything."""
    c = CONFIG["others"]
    file = netCDF4.Dataset("others", memory=download(c["url"]))
    first = datetime.date.fromisoformat(c["since"])
    days = file["time"][:].tolist()
    here = [
        n
        for n, t in enumerate(days)
        if (first + datetime.timedelta(t)).year == c["year"]
    ]
    lat, lon = (np.asarray(file[k][:], float) for k in ("lat", "lon"))
    area = np.asarray(file["area"][:], float)
    out = {}
    for name, key in dict(ground="bio", people="anth", every="total").items():
        rate = np.ma.filled(
            file[f"{key}_flux_opt"][here[0] : here[-1] + 1].astype(float), 0
        )
        out[name] = onto_boxes(lat, lon, np.nan_to_num(rate) * area).astype(np.float32)
    np.savez_compressed(HERE / "data/others.npz", **out)


def pixels():
    """Orbits over Algeria, pixel by pixel."""
    c = CONFIG["pixels"]
    page = download(f"{c['bucket']}?list-type=2&prefix={c['days']}").decode()
    south, north, west, east = c["within"]
    out = {}
    for key in re.findall(r"<Key>([^<]*)</Key>", page):
        start = re.search(r"CH4____(\d{8})T(\d\d)", key)
        if int(start.group(2)) not in c["hours"]:
            continue
        file = netCDF4.Dataset("orbit", memory=download(c["bucket"] + key))
        lat, lon = (np.asarray(file[k][:], float) for k in ("latitude", "longitude"))
        good = (lat > south) & (lat < north) & (lon > west) & (lon < east)
        good &= np.asarray(file["qa_value"][:]) >= 1
        if good.sum() < c["fewest"]:
            continue
        names = ["methane_mixing_ratio_bias_corrected", "methane_mixing_ratio_blended"]
        out[start.group(1)] = np.stack(
            [lat[good], lon[good], *(np.asarray(file[k][:])[good] for k in names)]
        ).astype(np.float32)
        print(start.group(1), good.sum(), flush=True)
    np.savez_compressed(HERE / "data/pixels.npz", **out)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        {"water": water, "others": others, "pixels": pixels}[name]()
