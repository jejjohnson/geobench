"""The figures of tutorial 17.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:draw_starts
"""

import json

import numpy as np
from hidden import FITS
from pages import draw

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "start": "One equation, many starts",
    "read": "Read a year, month after month",
}


def thin(rate):
    """A daily rate, on some days only."""
    return rounded(np.array(rate)[:: CONFIG["each"]], 4)


if __name__ == "__main__":
    fit = json.loads((FITS / "starts.json").read_text())
    week = CONFIG["sums"]
    draw(
        "latent_ode",
        "xev_latent_ode.md",
        "valencia-same-equation",
        FIGURES,
        dict(
            each=CONFIG["each"],
            sums=week,
            fan=[thin(v) for v in fit["fan"]],
            side=fit["side"],
            read=fit["read"],
            years=[
                dict(
                    rows=[[thin(v) for v in row] for row in one["rows"]],
                    rate=thin(one["rate"]),
                    counts=np.add.reduceat(
                        one["counts"], np.arange(0, fit["days"], week)
                    ).tolist(),
                    left=[int(sum(one["counts"][days:])) for days in fit["read"]],
                )
                for one in fit["forecasts"]
            ],
        ),
    )
