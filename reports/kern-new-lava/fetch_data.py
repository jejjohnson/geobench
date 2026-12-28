"""Seven Sentinel-2 images of the south-west of La Palma, from the web into `data/island.npz`.

    PYTHONPATH=src uv run --no-project --with rasterio,scipy,pyyaml python reports/kern-new-lava/fetch_data.py

A quarter of a minute. Run once; DVC keeps the result. The images are Element 84's public copy on AWS (`sentinel-cogs`, level 2A,
no login). `before` and `after` are the two images of the page. The other five only serve to draw the outline of the new lava: a
place that had plants in an earlier image and has none in any later one.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import binary_dilation, label

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
SERVER = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/27/R/YM"
CONFIG = read_settings(__file__)
BANDS = {
    "green": "B03",
    "red": "B04",
    "infrared": "B8A",
    "short 1": "B11",
    "short 2": "B12",
}
CLOUD, WATER = (0, 1, 3, 8, 9, 10, 11), 6  # classes of the agency's map of the scene
(WEST, NORTH), (WIDE, HIGH), CELL = CONFIG["corner"], CONFIG["size"], CONFIG["cell"]
FINE = CELL // 20


def raw(task):
    """One band of one image, on cells of 20 m."""
    scene, band = task
    with rasterio.open(f"{SERVER}/{CONFIG['scenes'][scene]}/{band}.tif") as f:
        window = from_bounds(
            WEST, NORTH - HIGH * CELL, WEST + WIDE * CELL, NORTH, f.transform
        )
        assert (
            f.bounds.left <= WEST
            and f.bounds.right >= WEST + WIDE * CELL
            and f.bounds.top >= NORTH
            and f.bounds.bottom <= NORTH - HIGH * CELL
        )
        return f.read(
            1,
            window=window.round_offsets().round_lengths(),
            out_shape=(HIGH * FINE, WIDE * FINE),
        )


def coarse(a):
    return a.reshape(HIGH, FINE, WIDE, FINE).astype(float).mean((1, 3))


def largest(mask):
    names, _ = label(mask)
    size = np.bincount(names.ravel())
    size[0] = 0
    return names == size.argmax()


if __name__ == "__main__":
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    pair, others = (
        ("before", "after"),
        [s for s in CONFIG["scenes"] if s not in ("before", "after")],
    )
    tasks = [(s, b) for s in pair for b in (*BANDS.values(), "SCL")] + [
        (s, BANDS[b]) for s in others for b in ("red", "infrared")
    ]
    with ThreadPoolExecutor(8) as pool:
        got = dict(zip(tasks, pool.map(raw, tasks), strict=True))
    images = {
        s: np.stack([coarse(got[s, b]) for b in BANDS.values()], -1) / 10000
        for s in pair
    }
    # land without clouds. The agency takes some old lava for water, so only the largest water is the sea
    out = np.zeros((HIGH, WIDE), bool)
    for s in pair:
        out |= largest(coarse(got[s, "SCL"] == WATER) > 0) | (
            coarse(np.isin(got[s, "SCL"], CLOUD)) > 0
        )
    land = ~binary_dilation(out, iterations=CONFIG["shore"])
    green = lambda red, infrared: (infrared - red) / (infrared + red)
    index = {
        s: green(coarse(got[s, BANDS["red"]]), coarse(got[s, BANDS["infrared"]]))
        for s in others
    }
    old, new = (
        np.max([v for s, v in index.items() if s.startswith(w)], 0)
        for w in ("old", "new")
    )
    bare = (old > CONFIG["bare"]) & (new < CONFIG["bare"])
    lava = largest(land & bare & (old - new > CONFIG["drop"]))
    print(
        land.sum(),
        "pixels of land,",
        round(lava.sum() * CELL**2 / 1e6, 1),
        "km2 of lava",
    )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/island.npz",
        land=land,
        lava=lava,
        bands=list(BANDS),
        **{s: images[s].astype(np.float32) for s in pair},
    )
