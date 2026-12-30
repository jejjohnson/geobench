"""The figures of the page on the two spaces. The browser solves for the weights itself, from the dot products of the maps.

    pixi run dvc repro reports/kern-winter-rain/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/spaces.mjs`. The map is `../kern-world-map/world.js`.
"""

import json
import sys

import numpy as np
from model import HERE, winters

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "rain": "The sea in November, and the rain that followed",
    "weights": "The weight map as a sum of Novembers",
    "leftover": "What a weight per winter says",
    "clock": "Seconds in both spaces",
    "patterns": "The same patterns in both spaces",
    "similar": "A forecast from similarities",
    "ahead": "Every winter from the ones before",
}
STEP = CONFIG["step"]  # °C, one step of the coarse maps


def coarse(X, cells, share):
    """Means over 4 x 4 degrees, for the browser: the block of each cell, and one row of blocks for each map."""
    block = (cells[:, 0] + 88) // 4 * 90 + cells[:, 1] // 4
    names, block = np.unique(block, return_inverse=True)
    into = np.zeros((len(cells), len(names)))
    into[np.arange(len(cells)), block] = share
    return block, X / np.sqrt(share) @ (into / into.sum(0))


if __name__ == "__main__":
    X, rain, year, cells, share = winters()
    said = json.loads((HERE / "fits/spaces.json").read_text())
    clock = json.loads((HERE / "fits/clock.json").read_text())
    block, maps = coarse(X, cells, share)
    with np.load(HERE / "fits/maps.npz") as m:
        warm, series = m["warm"], m["series"]
        patterns = (
            m["patterns"]
            / np.sqrt(share)[:, None]
            * np.sqrt(np.array(said["values"][:6]) / said["N"])
        )
    data = dict(
        sea=dict(cells=pack((cells[:, 0] + 88) / 2 * 180 + cells[:, 1] / 2), warmer=pack(100 * X[-1] / np.sqrt(share))),
        block=pack(block), blocks=maps.shape[1], step=STEP, maps=pack(np.clip(maps / STEP, -127, 127), np.int8), K=pack(1e4 * X @ X.T),
        year=year.tolist(), rain=rain[:-1].tolist(), warm=warm.round(2).tolist(), ridge=said["left_out"]["ridge"],
        values=np.round(said["values"], 4).tolist(), patterns=[pack(100 * p) for p in patterns.T], series=series.T.round(3).tolist(),
        forward=[{k: round(v, 3) for k, v in r.items()} for r in said["forward"]], next=said["next"],
        clock={k: np.array(clock[k]).tolist() for k in ("cells", "wide", "rows", "tall")},
    )  # fmt: skip
    write(HERE, "spaces", FIGURES, data, [HERE.parent / "kern-world-map/world.js"])
