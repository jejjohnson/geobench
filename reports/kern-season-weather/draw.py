"""The figures of the page on sums, products and amplitudes. The browser computes every kernel and fits with it.

    pixi run dvc repro reports/kern-season-weather/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/combine.mjs`. The four pictures of a kernel are
`../kern-ligurian-sea/recipe.js`.
"""

import json
import sys

import numpy as np
from combine import FORGET, HERE, YEAR, sea


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import write  # noqa: E402


FIGURES = {
    "add": "Season and weather",
    "lead": "What the weather part is good for",
    "times": "A season that slowly changes",
    "months": "Summer is less certain than winter",
    "amplitude": "One size, or a size that follows the season",
}


def figure_data():
    said = json.loads((HERE / "fits/combine.json").read_text())
    lead = said["lead"]
    return dict(
        sea=sea(),
        settings={k: dict(settings=v["settings"], noise=v["noise"]) for k, v in said["compare"]["models"].items()}, forget=FORGET * YEAR,
        lead=dict(starts=lead["starts"], shown=lead["shown"], rmse={k: np.round(v, 3).tolist() for k, v in lead["rmse"].items()}), months=said["months"],
    )  # fmt: skip


if __name__ == "__main__":
    write(
        HERE,
        "combine",
        FIGURES,
        figure_data(),
        shared=[HERE.parent / "kern-ligurian-sea/recipe.js"],
    )
