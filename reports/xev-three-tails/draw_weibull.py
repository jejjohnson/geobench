"""The figures of tutorial 4.4, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-three-tails/dvc.yaml:draw_weibull
"""

import json

from figures import draw
from laws import CONFIG, HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "approach": "The curve and its ceiling",
    "growing": "The ceiling after each year of the record",
    "cap": "If you knew the ceiling",
    "made": "Made-up records with a known ceiling",
}


def tidy(row):
    """Two decimals, and None where there is no ceiling."""
    return [None if v is None else round(v, 2) for v in row]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/weibull.json").read_text())
    asked = read_settings(HERE / "fit_weibull.py")
    draw(
        "weibull",
        "xev_weibull.md",
        "seville-ceiling",
        FIGURES,
        dict(
            first=fit["first"],
            maxima=rounded(fit["maxima"], 1),
            period=CONFIG["period"],
            law=rounded(fit["law"], 4),
            curve={k: rounded(v, 3) for k, v in fit["curve"].items()},
            **{"from": asked["from"]},
            growing=[
                dict(ceiling=tidy(g["ceiling"]), best=tidy([g["best"]])[0])
                for g in fit["growing"]
            ],
            known=[
                dict(
                    cap=round(k["cap"], 2),
                    evidence=round(k["evidence"], 3),
                    level=rounded(k["level"], 2),
                    best=rounded(k["best"], 5),
                )
                for k in fit["known"]
            ],
            made=fit["made"],
            after=asked["made"]["after"],
        ),
    )
