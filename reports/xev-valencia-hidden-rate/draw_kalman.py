"""The figures of tutorial 17.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:draw_kalman
"""

import json

import numpy as np
from hidden import FITS
from pages import draw

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "curves": "A fast curve and a slow one",
    "update": "One count, and a Gaussian in its place",
    "walk": "The filter, month after month",
}


if __name__ == "__main__":
    fit = json.loads((FITS / "kalman.json").read_text())
    count, season = np.array(fit["count"]), np.array(fit["curves"]["season"])
    walk, found = fit["walk"], fit["curves"]
    last = slice(-len(walk["m"]), None)
    totals, usual = (v.reshape(-1, 12).sum(1) for v in (count, season))
    draw(
        "markov_intensity",
        "xev_markov_intensity.md",
        "valencia-two-memories",
        FIGURES,
        dict(
            z=CONFIG["z"],
            update=CONFIG["update"],
            curves=dict(
                year=int(fit["first"][:4]),
                years=rounded(totals / usual, 3),
                totals=totals.tolist(),
                slow=[rounded(np.exp(v), 3) for v in found["slow"]],
                fast=[rounded(np.exp(v), 2) for v in found["fast"]],
            ),
            walk=dict(
                first=walk["first"],
                count=count[last].tolist(),
                season=rounded(season[last], 2),
                base=rounded(walk["base"], 3),
                **{k: rounded(walk[k], 3) for k in "mvMV"},
                **{
                    k: rounded(np.array(v)[last], 2)
                    for k, v in zip(
                        ("middle", "low", "high"), found["rate"], strict=True
                    )
                },
            ),
        ),
    )
