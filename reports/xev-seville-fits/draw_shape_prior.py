"""The figures of tutorial 6.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-seville-fits/dvc.yaml:draw_shape_prior
"""

import json

import numpy as np
from laws import CONFIG as SHARED
from pages import draw
from shared import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "alone": "What a prior believes about rare heat",
    "update": "Prior times record",
    "elsewhere": "The shape of heat in the rest of Iberia",
    "judge": "The right prior, and the wrong one",
}
CONFIG = read_settings(__file__)


def short(rows, digits):
    return [rounded(r, digits) for r in rows]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/shape_prior.json").read_text())
    asked = read_settings(HERE / "fit_shape_prior.py")
    lo, hi, n = CONFIG["bins"]
    shapes = np.array(fit["away"].pop("shapes"))
    counts = np.histogram(shapes, np.linspace(lo, hi, n + 1))[0]
    draw(
        "shape_prior",
        "xev_shape_prior.md",
        "seville-shape-priors",
        FIGURES,
        dict(
            first=fit["first"],
            maxima=rounded(fit["maxima"], 1),
            period=SHARED["period"],
            names=fit["names"],
            heat=fit["heat"],
            hottest=CONFIG["hottest"],
            shapes=rounded(fit["shapes"], 3),
            priors=short(fit["priors"], 5),
            periods=asked["periods"],
            alone={
                k: dict(above=v["above"], levels=short(np.minimum(v["levels"], 999), 1))
                for k, v in fit["alone"].items()
            },
            seville={
                k: dict(
                    said=rounded(v["said"], 4),
                    shape=short(v["shape"], 3),
                    level=short(v["level"], 2),
                )
                for k, v in fit["seville"].items()
            },
            away=dict(
                fit["away"],
                bins=CONFIG["bins"],
                shares=rounded(counts / len(shapes), 4),
                years=fit["away"]["years"],
            ),
            judge=fit["judge"],
        ),
    )
