"""Pieces of Sentinel-2 pictures over the two places of chapter 11, every pass of a year.
Not a stage: `data.dvc` holds what it wrote."""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def get(url):
    return urlopen(url, timeout=60).read().decode()


def names(prefix, more=""):
    """The files, or with a delimiter the folders, under a prefix of the archive."""
    found, page = [], ""
    while page is not None:
        answer = json.loads(get(f"{CONFIG['list']}?prefix={prefix}{more}{page}"))
        found += answer.get("prefixes", []) + [
            i["name"] for i in answer.get("items", [])
        ]
        token = answer.get("nextPageToken")
        page = f"&pageToken={token}" if token else None
    return found


def one(folder, place):
    """One pass: its bands as reflectances, and what is known about it. None if it is cloudy."""
    name = folder.rstrip("/").split("/")[-1]
    craft, _, taken, baseline, orbit = name.split("_")[:5]
    files = names(f"{folder}GRANULE/")
    if (
        len(
            [
                f
                for f in files
                if f.endswith((*(f"_{b}.jp2" for b in CONFIG["bands"]), "MTD_TL.xml"))
            ]
        )
        < 5
    ):
        return None  # the archive holds the folder and not the pictures
    about = get(
        f"{CONFIG['host']}/{next(f for f in files if f.endswith('MTD_TL.xml'))}"
    )
    number = lambda tag: float(re.search(tag + r"[^>]*>\s*([\d.]+)", about)[1])
    clouds = number("<CLOUDY_PIXEL_PERCENTAGE")
    if clouds > place["clouds"]:
        return None
    sun = number(r"<Mean_Sun_Angle>\s*<ZENITH_ANGLE")
    view = number(r'<Mean_Viewing_Incidence_Angle bandId="12">\s*<ZENITH_ANGLE')
    offset = CONFIG["offset"] if int(baseline[1:]) >= 400 else 0
    latitude, longitude = place["middle"]
    half, bands = place["half"], []
    for band, fine in CONFIG["bands"].items():
        file = next(f for f in files if f.endswith(f"_{band}.jp2") and "IMG_DATA" in f)
        with rasterio.open(f"/vsicurl/{CONFIG['host']}/{file}") as f:
            x, y = transform("EPSG:4326", f.crs, [longitude], [latitude])
            row, column = (int(i) // fine * fine for i in f.index(x[0], y[0]))
            n = half * fine
            cut = f.read(1, window=Window(column - n, row - n, 2 * n, 2 * n))
        cut = np.where(cut > 0, cut.astype(float), np.nan)  # 0 is outside the strip
        cut = cut.reshape(2 * half, fine, 2 * half, fine).mean((1, 3))
        bands.append((cut + offset) * CONFIG["scale"])
    about = dict(
        day=taken[:8],
        craft=craft,
        orbit=orbit,
        sun=sun,
        view=view,
        clouds=clouds,
        baseline=baseline,
    )
    return about, np.array(bands, "float32")


def first(folders, place):
    """The newest processing of a day that the archive has in full."""
    return next((g for f in sorted(folders)[::-1] if (g := one(f, place))), None)


def year(name):
    place = CONFIG["places"][name]
    folders = {}
    for folder in names(f"tiles/{place['tile']}/", "&delimiter=/"):
        taken = re.search(r"_MSIL1C_(\d{8})", folder)
        if taken and place["from"] <= taken[1] <= place["to"]:
            folders.setdefault(taken[1], []).append(folder)
    with ThreadPoolExecutor(CONFIG["at_once"]) as pool:
        got = [g for g in pool.map(lambda f: first(f, place), folders.values()) if g]
    got.sort(key=lambda g: g[0]["day"])
    got = [g for g in got if np.isfinite(g[1]).all()]
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / f"data/{name}.npz", bands=np.array([g[1] for g in got]))
    (HERE / f"data/{name}.json").write_text(json.dumps([g[0] for g in got], indent=1))
    print(name, len(folders), "passes,", len(got), "kept")


if __name__ == "__main__":
    os.environ |= {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "3",
    }
    for name in sys.argv[1:] or CONFIG["places"]:
        year(name)
