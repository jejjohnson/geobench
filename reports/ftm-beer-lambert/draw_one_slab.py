"""The figures of tutorial 8.1, from the saved numbers. Nothing is computed here.

pixi run dvc repro reports/ftm-beer-lambert/dvc.yaml:draw_one_slab
"""

import json

from figures import draw
from gas import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "sheets": "A slab of gas, cut into sheets",
    "colours": "Ten wavenumbers of light behind the slab",
    "growth": "How the darkness of a band grows with the gas",
    "back": "From the darkness back to the gas",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/slab.json").read_text())
    every = slice(None, None, 4)  # of the band's table, which stays good to 1 part in 100,000
    draw(
        "one_slab",
        "methane-one-slab",
        FIGURES,
        dict(
            present=round(fit["present"], 8),
            mean_k=round(fit["mean_k"], 5),
            noise=read_settings(HERE / "fit_slab.py")["noise"],
            nu=rounded(fit["nu"], 2),
            k=rounded(fit["k"], 3),
            times=rounded(fit["times"], 5),
            dark=rounded(fit["dark"], 7),
            slant=rounded(fit["slant"][every], 9),
            curve=rounded(fit["curve"][every], 7),
        ),
    )
