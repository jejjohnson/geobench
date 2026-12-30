"""The figures of tutorial 8.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-moving-heat/dvc.yaml:draw_gp_trend
"""

import json

import numpy as np
from moving import HERE
from pages import draw, record

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_gp_trend.py")
FIGURES = {
    "prior": "What a lengthscale claims",
    "lengths": "One lengthscale at a time",
    "known": "What the record knows about the lengthscale",
    "future": "After the last year",
    "gap": "Fifteen years that are hidden",
}


def thin(row):
    """The two lines of a curve, short enough for a page."""
    return {k: rounded(row[k], 2) for k in ("location", "level")}


def before(lengths):
    """The prior of the lengthscale on the grid of the fits."""
    centre, spread = ASKED["length_prior"]
    share = np.exp(-0.5 * (np.log(np.array(lengths) / centre) / spread) ** 2)
    return share / share.sum()


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/gp_trend.json").read_text())
    later = json.loads((HERE / "fits/linear_trend.json").read_text())["later"]
    base = {k: v for k, v in record().items() if k in ("first", "maxima", "period")}
    draw(
        "gp_trend",
        "xev_gp_trend.md",
        "seville-gp-trend",
        FIGURES,
        dict(
            base,
            size=ASKED["size"],
            prior=[
                dict(length=v, draws=rounded(row, 2))
                for v, row in zip(ASKED["dial"], fit["prior"], strict=True)
            ],
            dial=[
                dict(length=r["length"], location=rounded(r["location"][:72], 2))
                for r in fit["dial"]
            ],
            known=dict(
                lengths=rounded(fit["lengths"], 1),
                before=rounded(before(fit["lengths"]), 4),
                after=rounded(np.sum(fit["curves"]["gp"]["shares"], 1), 4),
            ),
            years=[int(v) for v in fit["years"]],
            curves={k: thin(fit["curves"][k]) for k in ("gp", "both")},
            hidden=ASKED["hidden"],
            gap={k: rounded(v["location"][:72], 2) for k, v in fit["gap"].items()},
            later=later,
        ),
    )
