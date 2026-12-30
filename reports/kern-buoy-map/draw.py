"""The figures of the page on averages.

    pixi run dvc repro reports/kern-buoy-map/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/smooth.mjs`.
"""

import json
import sys

import numpy as np
from buoys import HERE, folds, hours

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "along": "An average, a line and a solve along the Atlantic",
    "gaps": "The sea temperature between the buoys",
    "widths": "The error for each width",
    "sided": "Where all the neighbours are on one side",
}
HOUR = CONFIG["hour"]  # 15 September 2021, 15 UTC
WEST, EAST, SOUTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
)  # the strip of the first figure


def cells():
    """The cells of 2 degrees of the sea that the satellite sees, as row and column."""
    with np.load(HERE.parent / "kern-world-map/data/december.npz") as d:
        good = np.isfinite(d["warmer"]).all(0)
        lat, lon = np.meshgrid(d["latitude"], d["longitude"], indexing="ij")
    lat, lon = lat[good].astype(float), (lon[good] + 180.0) % 360 - 180
    # within 72 degrees of the point below the satellite
    q = np.cos(np.radians(lat)) * np.cos(np.radians(lon + 75.2)) > np.cos(
        np.radians(72)
    )
    return dict(lat=pack(lat[q]), lon=pack(lon[q]))


if __name__ == "__main__":
    said = json.loads((HERE / "fits/smooth.json").read_text())
    h = hours()[HOUR]
    (lat, lon), y = h["places"].T, h["y"]
    q = (lon > WEST) & (lon < EAST) & (lat > SOUTH)
    table = {
        k: [
            [v[0], *([v[1]] if k == "solve" else []), round(v[-1], 3)]
            for v in said["table"][k]
        ]
        for k in ("average", "fair", "line", "solve")
    }
    side = dict(
        cut=np.round(said["side"]["cut"], 2).tolist(),
        alone=np.round(said["side"]["alone"]).tolist(),
        errors={k: np.round(v, 3).tolist() for k, v in said["side"]["errors"].items()},
    )
    data = dict(
        sea=cells(),
        buoys=dict(
            lat=pack(100 * lat),
            lon=pack(100 * lon),
            y=pack(100 * y),
            fold=pack(folds(len(y)), np.int8),
        ),
        strip=dict(x=lat[q].round(2).tolist(), y=y[q].round(2).tolist()),
        table=table,
        nearest=round(said["ways"]["nearest"]["error"], 3),
        side=side,
    )
    write(HERE, "smooth", FIGURES, data)
