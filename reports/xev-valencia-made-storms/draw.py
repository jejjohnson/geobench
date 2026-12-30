"""The figures of the page on making events, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-valencia-made-storms/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/poisson_sampling.mjs`, the module with every figure that
pyrox's page loads (`docs/xtreme/figures/poisson_sampling.mjs`). The same files go to `docs/apps/browser/data/`, for the
page of the bench `valencia-made-storms` in the browser.
"""

import json

import numpy as np
from made import CONFIG as MADE, HERE, RATE, YEARS, by_inversion, fitted, many, real

from geobench.tutorials.figures import (
    figure_module,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


REPORTS = HERE.parent
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/valencia-made-storms"
BORROWED = {
    REPORTS / "gp-dust-gaps/dust.js": ("dice",),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-valencia-rain-season/storms.js": ("rateAt", "dayName", "monthTicks"),
    REPORTS / "xev-seville-hottest-day/seville.js": ("arrows",),
}
FIGURES = {
    "inversion": "Points thrown on the clock, and read back on the calendar",
    "darts": "Darts under a ceiling, kept if they land under the rate",
    "months": "The storms of each month, made in four ways",
    "lineup": "Four records of storms: one of them is real",
    "close": "The chance of two storms close together",
}


def records():
    """The real record among made ones: for each, the year and the day of each storm."""
    times, mask = many(
        by_inversion, CONFIG["records"] * YEARS, CONFIG["seed"], fitted()
    )
    made = [
        (times[i :: CONFIG["records"]], mask[i :: CONFIG["records"]])
        for i in range(CONFIG["records"])
    ]
    made.insert(CONFIG["place"], real())
    return [
        [[int(y), int(t[y, k] * 365)] for y, k in zip(*np.nonzero(m), strict=True)]
        for t, m in made
    ]


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    asked = fit["questions"]
    return dict(
        beta=rounded(np.asarray(fitted()), 5),
        spare=MADE["spare"],
        peak=round(fit["peak"], 2),
        first=RATE["years"][0],
        years=YEARS,
        made=fit["years"],
        exact=rounded(fit["exact"], 4),
        months={k: rounded(v, 4) for k, v in fit["made"].items()},
        low=FIT["low"],
        coarse=FIT["coarse"],
        records=records(),
        place=CONFIG["place"],
        curves={
            k: rounded(asked[k]["curve"], 4) for k in ("seasonal", "constant", "record")
        },
        usual=[rounded(v, 4) for v in fit["usual_curve"]],
    )


if __name__ == "__main__":
    if RATE["inside"] != 0.9:
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_poisson_sampling.md",
        [HERE / "storms.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder,
            "poisson_sampling",
            module,
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
        print(sizes)
