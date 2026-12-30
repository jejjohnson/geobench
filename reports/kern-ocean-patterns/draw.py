"""The figures of the page on how much a kernel holds.

    pixi run dvc repro reports/kern-ocean-patterns/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/rank.mjs`. The map is `../kern-world-map/world.js`.
"""

import json
import sys

import numpy as np
from patterns import HERE, NAMES


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


sys.path.insert(1, str(HERE.parent / "kern-world-map"))
from globe import december  # noqa: E402


FIGURES = {
    "maps": "One map from three kernels",
    "fall": "How fast the eigenvalues fall",
    "pattern": "The patterns of a kernel",
    "grow": "More readings",
    "less": "Keep less",
}


def sea(year=2015):
    places, warmer = december(year)
    return dict(
        cells=pack((places[:, 0] + 88) / 2 * 180 + places[:, 1] / 2),
        warmer=pack(100 * warmer),
    )


if __name__ == "__main__":
    said = json.loads((HERE / "fits/patterns.json").read_text())
    kernels = {}
    for k in NAMES:
        one = said[k]
        values = {
            n: pack(1000 * np.log10(np.maximum(one["values"][n], 1e-6)))
            for n in ("300", "1000", "3000")
        }
        kernels[k] = dict(
            held=np.round(one["held"], 2).tolist(),
            error=np.round(one["error"], 4).tolist(),
            values=values,
            less={q: np.round(v, 4).tolist() for q, v in one["less"].items()},
        )
    with np.load(HERE / "fits/maps.npz") as m:
        maps, patterns = (
            {k: pack(100 * m[k]) for k in NAMES},
            [pack(100 * p) for p in m["patterns"].T],
        )
    write(
        HERE,
        "rank",
        FIGURES,
        dict(
            sea=sea(),
            noise=said["noise"],
            counts=said["counts"],
            keep=said["keep"],
            shown=said["shown"],
            kernels=kernels,
            maps=maps,
            patterns=patterns,
        ),
        [HERE.parent / "kern-world-map/world.js"],
    )
