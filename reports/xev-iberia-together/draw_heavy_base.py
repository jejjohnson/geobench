"""The figures of tutorial 14.6, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:draw_heavy_base
"""

import json

import numpy as np
from boards import draw
from fit_heavy_base import BASES, log_tail
from fit_heavy_base_tests import CONFIG as TESTS
from together import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "bases": "Four places to start from",
    "beyondData": "Where the data end, the base speaks",
    "valencia": "The storms of València",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/heavy_base.json").read_text())
    z = np.linspace(0, CONFIG["furthest"], 121)
    bases = {
        name: np.round(
            np.asarray(log_tail(name, np.maximum(z, 1e-12), TESTS["shape"]))
            / np.log(10),
            3,
        ).tolist()
        for name in BASES
    }
    data = fit | dict(
        made=json.loads((HERE / "fits/heavy_base_tests.json").read_text()),
        plain=json.loads((HERE / "fits/plain_tail.json").read_text())["curve"],
        bases=dict(z=z.tolist(), **bases),
        values=TESTS["values"],
    )
    draw("heavy_base", "valencia-heavy-base", FIGURES, data, mapped=False)
