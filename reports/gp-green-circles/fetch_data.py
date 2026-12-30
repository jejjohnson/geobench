"""A year of Sentinel-2 over irrigated fields in Kansas. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml,rasterio python fetch_data.py

One public source, no login: the Sentinel-2 Level-2A scenes on AWS, found with Element 84's Earth Search.
"""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
SEARCH = "https://earth-search.aws.element84.com/v1/search"


def scenes():
    """The scenes of the year, by date. They are found by a point in the middle of the tile."""
    year, tile = CONFIG["year"], CONFIG["tile"]
    ask = dict(
        collections=["sentinel-2-c1-l2a"],
        intersects=dict(type="Point", coordinates=[-101.0, 37.77]),
        datetime=f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
        limit=250,
    )
    call = urllib.request.Request(
        SEARCH, json.dumps(ask).encode(), {"content-type": "application/json"}
    )
    found = json.loads(urllib.request.urlopen(call, timeout=120).read())["features"]
    return sorted(
        (s for s in found if s["properties"]["grid:code"] == tile),
        key=lambda s: s["properties"]["datetime"],
    )


def one(scene):
    """The index (nir − red) / (nir + red) of every cell, and if all of the cell is clear."""
    n, (west, north) = CONFIG["cells"], CONFIG["corner"]
    side = n * CONFIG["cell"]
    band = {}
    for name in ("red", "nir08", "scl"):
        with rasterio.open(scene["assets"][name]["href"]) as file:
            window = from_bounds(west, north - side, west + side, north, file.transform)
            how = Resampling.nearest if name == "scl" else Resampling.average
            raw = file.read(1, window=window, out_shape=(2 * n, 2 * n), resampling=how)
            band[name] = (
                raw
                if name == "scl"
                else np.where(raw == 0, np.nan, raw * file.scales[0] + file.offsets[0])
            )
    four = {
        k: v.reshape(n, 2, n, 2).swapaxes(1, 2).reshape(n, n, 4)
        for k, v in band.items()
    }
    red, nir = four["red"].mean(-1), four["nir08"].mean(-1)
    clear = np.isin(four["scl"], CONFIG["clear"]).all(-1) & np.isfinite(red + nir)
    return (nir - red) / (nir + red), clear


if __name__ == "__main__":
    found = scenes()
    with ThreadPoolExecutor(12) as pool:
        index, clear = (np.array(a) for a in zip(*pool.map(one, found), strict=True))
    days = [
        int(
            (
                np.datetime64(s["properties"]["datetime"][:10])
                - np.datetime64(f"{CONFIG['year']}-01-01")
            ).astype(int)
        )
        for s in found
    ]
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/fields.npz",
        day=days,
        index=np.where(clear, index, np.nan).astype(np.float32),
    )
    print(len(days), "scenes,", clear.mean().round(2), "of the cells clear")
