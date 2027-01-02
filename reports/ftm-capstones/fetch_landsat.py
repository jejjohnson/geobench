"""Pieces of every Landsat 8 picture of a year over the well of chapter 11. Not a stage:
`data.dvc` holds what it wrote."""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def folders(tile):
    """The pictures of a path and row in the year, real-time copies left out."""
    found = []
    for year in (CONFIG["from"][:4], CONFIG["to"][:4]):
        prefix = f"LC08/01/{tile}/LC08_L1TP_{tile.replace('/', '')}_{year}"
        answer = download(f"{CONFIG['list']}?prefix={prefix}&delimiter=/")
        found += json.loads(answer).get("prefixes", [])
    day = lambda f: f.rstrip("/").split("/")[-1].split("_")[3]
    return [
        f
        for f in found
        if "_RT/" not in f and CONFIG["from"] <= day(f) < CONFIG["to"]
    ]


def one(folder):
    """One picture: the sunlight that comes back in each band, and what is known about
    it. None if the place isn't in it."""
    name = folder.rstrip("/").split("/")[-1]
    stem = f"{CONFIG['host']}/{folder}{name}"
    about = download(f"{stem}_MTL.txt").decode()
    number = lambda key: float(re.search(rf"\b{key} = ([-\d.E]+)", about)[1])
    height, half, bands = number("SUN_ELEVATION"), CONFIG["half"], []
    for band in CONFIG["bands"]:
        with rasterio.open(f"/vsicurl/{stem}_{band}.TIF") as f:
            latitude, longitude = CONFIG["middle"]
            x, y = transform("EPSG:4326", f.crs, [longitude], [latitude])
            row, column = f.index(x[0], y[0])
            if not (half < row < f.height - half and half < column < f.width - half):
                return None
            box = Window(int(column) - half, int(row) - half, 2 * half, 2 * half)
            cut = f.read(1, window=box).astype(float)
            crs = str(f.crs)
        if not cut.all():
            return None
        k = band[1:]
        light = cut * number(f"REFLECTANCE_MULT_BAND_{k}")
        light += number(f"REFLECTANCE_ADD_BAND_{k}")
        bands.append(light / np.sin(np.radians(height)))
    return (
        dict(
            name=name,
            day=name.split("_")[3],
            time=re.search(r'SCENE_CENTER_TIME = "([\d:]+)', about)[1],
            sun=90 - height,
            clouds=number("CLOUD_COVER_LAND"),
            crs=crs,
        ),
        np.array(bands, "float32"),
    )


if __name__ == "__main__":
    os.environ |= {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "3",
    }
    every = [f for tile in CONFIG["tiles"] for f in folders(tile)]
    with ThreadPoolExecutor(CONFIG["at_once"]) as pool:
        got = [g for g in pool.map(one, every) if g]
    got.sort(key=lambda g: g[0]["day"])
    np.savez_compressed(HERE / "data/landsat.npz", bands=np.array([g[1] for g in got]))
    (HERE / "data/landsat.json").write_text(json.dumps([g[0] for g in got], indent=1))
    print(len(every), "pictures,", len(got), "kept")
