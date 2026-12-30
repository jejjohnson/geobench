"""The figures of the page on the inhomogeneous Poisson process, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-valencia-rain-season/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/seasonal_poisson.mjs`, the module with every figure that
pyrox's page loads (`docs/xtreme/figures/seasonal_poisson.mjs`). The same files go to `docs/apps/browser/data/`, for the
page of the bench `valencia-rain-season` in the browser.
"""

import json

import numpy as np
from season import CONFIG as KEPT
from season import HERE, phase_of, storms

from geobench.tutorials.figures import (
    figure_module,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


REPORTS = HERE.parent
CONFIG = read_settings(__file__)
BROWSER = REPORTS.parent / "docs/apps/browser/data/valencia-rain-season"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("quantile", "ends", "arrows"),
}
FIGURES = {
    "calendar": "88 years of storms in València, by the day of the year",
    "rate": "Three rates for the storms of the year",
    "chance": "The chance of at least one storm in a window",
    "clock": "The clock of the season",
}


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    draws = np.load(HERE / "fits/draws.npz")["all"]
    table = storms()
    rows = zip(
        table.year.tolist(),
        rounded(table.phase, 4),
        rounded(table.rain, 1),
        strict=True,
    )
    date, days = CONFIG["start"]
    return dict(
        years=KEPT["years"],
        heavy=KEPT["heavy"],
        waves=KEPT["waves"],
        storms=list(rows),
        draws=rounded(draws[:: len(draws) // CONFIG["kept"]], 3),
        start=[round(phase_of(date) * 365), days],
        fit=dict(
            storms=fit["storms"],
            years=fit["years"],
            most_likely=[rounded(b, 4) for b in fit["most_likely"]],
            months=dict(
                counts=fit["months"]["counts"], rate=rounded(fit["months"]["rate"], 3)
            ),
            scores={
                k: dict(gain=round(v["gain"], 1)) for k, v in fit["scores"].items()
            },
        ),
    )


if __name__ == "__main__":
    if KEPT["inside"] != 0.9:
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_seasonal_poisson.md",
        [HERE / "storms.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder,
            "seasonal_poisson",
            module,
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
        print(sizes)
