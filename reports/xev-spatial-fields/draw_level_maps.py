"""The figures of tutorial 13.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-spatial-fields/dvc.yaml:draw_level_maps
"""

import json

import numpy as np
from fields import HERE
from fit_levels import CONFIG as FIT
from sheets import network
from show import show

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "levelmap": "The 100-year level, and its range",
    "possible": "The middle map and possible maps",
    "land": "How much land is above a height",
    "pipe": "Where is the pipe large enough?",
    "rare": "Unseen gauges, far out",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/levels.json").read_text())
    maps = np.load(HERE / "fits/levels.npz")
    show(
        "level_maps",
        "xev_level_maps.md",
        "iberia-level-maps",
        FIGURES,
        network()
        | dict(
            ask=CONFIG["ask"],
            over=CONFIG["over"],
            period=FIT["period"],
            periods=FIT["periods"],
            shown=FIT["shown"],
            # tenths of a mm, one after the other: cell, period, middle and ends
            curves=pack(maps["curves"].ravel(), scale=10),
            steps=pack(maps["steps"].ravel(), scale=10),
            quantiles=rounded(np.linspace(0, 1, FIT["steps"]), 4),
            smooth=pack(maps["smooth"][:, 0], scale=10),
            some=pack(maps["some"].ravel(), scale=10),
            ladder=fit["ladder"],
            share=dict(
                middle=rounded(fit["share"]["middle"], 4),
                draws=[rounded(r, 4) for r in fit["share"]["draws"]],
            ),
            tests={k: v["tests"] for k, v in fit["models"].items()},
        ),
    )
