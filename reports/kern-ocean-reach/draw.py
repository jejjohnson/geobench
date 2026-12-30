"""The figures of the page on how to choose a length.

    pixi run dvc repro reports/kern-ocean-reach/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/reach.mjs`. The map is `../kern-world-map/world.js`.
"""

import json
import sys

import numpy as np
from reach import HERE, NOISE, crowded, december, readings

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "map": "What the length does",
    "rules": "Four ways to choose the length",
    "scores": "Scores that look at the readings",
    "crowded": "Where the readings are",
    "stretch": "A shorter reach from north to south",
}
YEAR = CONFIG["year"]


def small(one):
    curves = {
        k: np.round(one[k], 4).tolist()
        for k in ("error", "align", "centred", "left_out")
    }
    return curves | dict(
        ways={
            k: dict(ell=round(v["ell"], 3), error=round(v["error"], 4))
            for k, v in one["ways"].items()
        }
    )


if __name__ == "__main__":
    said = json.loads((HERE / "fits/reach.json").read_text())
    runs = {
        n: {k: small(v) for k, v in one.items()}
        for n, one in (said["even"] | {"crowded": said["crowded"]}).items()
    }
    stretched = [
        dict(stretch=s, error=round(v["left_out"]["error"], 4))
        for s, v in zip(said["stretches"], said["stretched"])
    ]
    places, warmer = december(YEAR)
    sea = dict(
        cells=pack((places[:, 0] + 88) / 2 * 180 + places[:, 1] / 2),
        warmer=pack(100 * warmer),
    )
    _, _, seen, y = readings(YEAR, 300)
    data = dict(
        sea=sea,
        noise=NOISE,
        lengths=said["lengths"],
        runs=runs,
        stretched=stretched,
        seen=seen.tolist(),
        read=np.round(y, 3).tolist(),
        even=readings(YEAR, 1000)[2].tolist(),
        crowd=crowded(YEAR)[2].tolist(),
    )
    write(HERE, "reach", FIGURES, data, [HERE.parent / "kern-world-map/world.js"])
