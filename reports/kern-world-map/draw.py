"""The figures of the page on valid kernels. The browser computes every matrix and every map.

    pixi run dvc repro reports/kern-world-map/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/valid.mjs`. `world.js` holds the map, for all pages of chapter 3.
"""

import sys

import numpy as np
from globe import HERE, december, draw_places

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "three": "Three similarities that contradict each other",
    "weights": "The weights of a kernel on the globe",
    "world": "The sea in December 2015, from 300 places",
}
YEAR = CONFIG["year"]


def sea(year=YEAR):
    """The map of one December for the browser: which cells are sea, how much warmer, and the places that we see."""
    places, warmer = december(year)
    cell = (places[:, 0] + 88) / 2 * 180 + places[:, 1] / 2
    return dict(
        cells=pack(cell),
        warmer=pack(100 * warmer),
        seen=pack(np.sort(draw_places(places, year))),
    )


if __name__ == "__main__":
    write(HERE, "valid", FIGURES, dict(sea=sea(), noise=0.01), [HERE / "world.js"])
