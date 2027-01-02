"""Writes `data/field.npz`: the ratio of two bands of Sentinel-2 over a gas field, on every
clear day of a year. Not a stage: `data.dvc` holds what it wrote."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def scenes():
    """The names of the scenes with few clouds and the height of their Sun (degrees), one
    a day."""
    c = CONFIG
    asked = {
        "collections": ["sentinel-2-l2a"],
        "query": {
            "grid:code": {"eq": f"MGRS-{c['tile']}"},
            "eo:cloud_cover": {"lte": c["clouds"]},
        },
        "datetime": "/".join(c["when"]),
        "limit": c["most"],
    }
    answer = requests.post(c["search"], json=asked, timeout=60)
    answer.raise_for_status()
    found = {}
    for f in sorted(answer.json()["features"], key=lambda f: f["id"]):
        sun = f["properties"]["view:sun_elevation"]
        found.setdefault(f["id"].split("_")[2], (f["id"], sun))
    return [found[day] for day in sorted(found)]


def read(name, band):
    """One band of our piece of a scene, in counts."""
    c, day = CONFIG, name.split("_")[2]
    (west, north), (rows, columns) = c["corner"], c["size"]
    pixel = c["pixel"]
    box = (west, north - rows * pixel, west + columns * pixel, north)
    folder = f"{c['archive']}/{c['folder']}/{day[:4]}/{int(day[4:6])}/{name}"
    with rasterio.open(f"{folder}/{band}.tif") as file:
        return file.read(
            1,
            window=from_bounds(*box, file.transform),
            out_shape=(rows, columns),
            resampling=rasterio.enums.Resampling.average,
        ).astype(float)


def one(scene):
    """The log ratio and the picture of a scene, or None if a part of it is missing."""
    above, below = (read(scene[0], b) for b in CONFIG["bands"]["ratio"])
    if not (above > 0).all() or not (below > 0).all():
        return None
    ratio = np.round(np.log(above / below) / CONFIG["step"])
    return *scene, ratio.astype("int16"), read(scene[0], CONFIG["bands"]["picture"])


if __name__ == "__main__":
    os.environ |= {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "5",
        "CURL_CA_BUNDLE": os.environ.get("SSL_CERT_FILE", ""),
    }
    with ThreadPoolExecutor(CONFIG["at_once"]) as pool:
        got = [g for g in pool.map(one, scenes()) if g]
    names, suns, ratios, pictures = zip(*got, strict=True)
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/field.npz",
        names=names,
        suns=suns,
        ratios=ratios,
        picture=np.median(pictures, 0).astype("uint16"),
    )
    print(len(names), "days")
