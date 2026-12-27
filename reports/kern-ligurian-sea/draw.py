"""The figures of the page on base kernels. The browser computes every kernel, draws from it and fits with it.

    pixi run dvc repro reports/kern-ligurian-sea/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/base.mjs`. `recipe.js` holds the four pictures, which
the other pages of chapter 2 use too.
"""

import json
import sys

import numpy as np
from model import CENTRE, ELL, HERE, RATIO, START, YEAR, buoy, daily, sea


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "station": "Ten years at one place in the sea",
    "length": "Length and size",
    "smooth": "Smoothness",
    "rough": "How smooth is the sea?",
    "lengths": "Many lengths at once",
    "again": "What comes back",
    "grow": "What keeps going",
    "forecast": "Eight kernels, six more years",
}


def figure_data():
    said = json.loads((HERE / "fits/base.json").read_text())
    kernels = said["compare"]["kernels"]
    hour, value = buoy()
    known, mean = daily()
    days = np.arange(hour[0] // 24, hour[-1] // 24 + 1)
    by_day = np.full(len(days), -1.0)
    by_day[known - days[0]] = 100 * mean
    row = np.full(hour[-1] - hour[0] + 1, -1.0)
    row[hour - hour[0]] = 100 * value
    first = int(np.ceil((2011 - START) * YEAR)) * 24 - hour[0]
    return dict(
        set=dict(ell=ELL, ratio=RATIO), sea=sea(), land=json.loads((HERE / "data/land.json").read_text()),
        daily=dict(first=round(float(START + days[0] / YEAR - CENTRE), 4), value=pack(by_day)), hours=dict(value=pack(row[first : first + 365 * 24])),
        best={k: v for k, v in kernels.items() if k not in ("waves", "mean")}, best_waves=kernels["waves"], best_mean=kernels["mean"], rough=said["roughness"],
    )  # fmt: skip


if __name__ == "__main__":
    write(HERE, "base", FIGURES, figure_data(), shared=[HERE / "recipe.js"])
