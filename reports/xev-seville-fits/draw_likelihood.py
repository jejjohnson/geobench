"""The figures of tutorial 6.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-seville-fits/dvc.yaml:draw_likelihood
"""

import json

import numpy as np
from laws import CONFIG, level
from pages import draw, record
from shared import HERE

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "record": "What each year says about the law",
    "climb": "Four ways to the top",
    "votes": "Who decides the shape?",
    "errors": "What a short record does to the shape",
}


def thinned(way, most=60):
    """A path up to its arrival: every step of a short one, and of a long one more at the start."""
    last = (
        len(way["at"]) - 1 if way["steps"] is None else way["steps"]
    )  # nothing moves once it has arrived
    index = np.arange(last + 1)
    if last > most:
        index = np.unique(np.append(0, np.geomspace(1, last, most).round())).astype(int)
    at = [rounded(way["at"][i], 3) for i in index]
    lost = [round(way["lost"][i], 3) for i in index]
    return dict(way, at=at, lost=lost, index=index.tolist())


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/likelihood.json").read_text())
    asked = read_settings(HERE / "fit_likelihood.py")
    lost = np.array(
        [[np.nan if q is None else q for q in row] for row in fit["surface"]["lost"]]
    )
    draw(
        "likelihood",
        "xev_likelihood.md",
        "seville-way-up",
        FIGURES,
        dict(
            record(),
            best=rounded(fit["best"], 5),
            level=round(float(level(CONFIG["period"], *fit["best"])), 2),
            surface=dict(
                scale=asked["surface"]["scale"],
                shape=asked["surface"]["shape"],
                lost=pack(np.minimum(lost, 300), scale=100, missing=-1),
            ),
            ways={
                k: {q: thinned(w) for q, w in v.items()} for k, v in fit["ways"].items()
            },
            votes={k: rounded(v, 4) for k, v in fit["votes"].items() if k != "guess"},
            bins=asked["judge"]["bins"],
            records=asked["judge"]["records"],
            judge={k: v for k, v in fit["judge"].items() if k != "contents"},
        ),
    )
