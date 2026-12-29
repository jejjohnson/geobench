"""The figures of the page on the tail of València's rain, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-valencia-wettest-day/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/normal_tail.mjs`, the module with every figure that pyrox's
page loads (`docs/xtreme/figures/normal_tail.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`valencia-wettest-day` in the browser.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rain import CONFIG as RAIN
from rain import NAMES, load

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
REPORTS = HERE.parent
SEVILLE = REPORTS / "xev-seville-hottest-day"
BROWSER = REPORTS.parent / "docs/apps/browser/data/valencia-wettest-day"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    SEVILLE / "seville.js": (
        "date",
        "decades",
        "quantile",
        "ends",
        "upright",
        "arrows",
        "reduced",
        "density",
        "above",
        "levelOf",
    ),
}
FIGURES = {
    "record": "Every day in València, and the wettest of each year",
    "days": "A mean and a spread, for every day, wet days and the wettest",
    "laws": "Two laws for the wettest day: the middle and the tail",
    "levels": "How much, how often",
    "check": "Does the law fit?",
    "growing": "What each law said, as the years came in",
    "cities": "The same two laws, for heat and for rain",
}


def figure_data():
    days, _, top = load()
    days = days.rain.reindex(
        pd.date_range(f"{top.index[0]}-01-01", f"{top.index[-1]}-12-31")
    )
    fit = json.loads((HERE / "fits/fit.json").read_text())
    with np.load(HERE / "fits/draws.npz") as file:
        draws = {k: pack(v, "f4") for k, v in file.items()}
    with np.load(SEVILLE / "fits/draws.npz") as file:
        draws |= {f"seville_gev_{k}": pack(file[k], "f4") for k in NAMES["gev"]}
    asked = read_settings(HERE / "fit.py")
    return dict(
        first=int(top.index[0]),
        rain=pack(days, scale=10, missing=-999),
        top=rounded(top.rain, 1),
        days=[str(d.date()) for d in top.day],
        storm=dict(year=asked["storm"], value=fit["storm"]["value"]),
        wet=RAIN["wet"],
        period=asked["period"],
        by_hand={
            k: {
                q: round(fit["by_hand"][k][q], 4)
                for q in ("mean", "sd", "away", "below_zero")
            }
            for k in ("every", "wet", "top")
        },
        draws=draws,
        best={law: rounded(fit[law]["best"], 4) for law in NAMES},
        check={
            law: {
                k: rounded(fit[law]["check"][k], 1) for k in ("fitted", "low", "high")
            }
            | {"outside": fit[law]["check"]["outside"]}
            for law in NAMES
        },
        growing={law: rounded(fit[law]["growing"], 1) for law in NAMES},
        seville=rounded(fit["seville"]["maxima"], 1),
    )


if __name__ == "__main__":
    if read_settings(HERE / "fit.py")["inside"] != 0.9:
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_normal_tail.md",
        [HERE / "rain.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        print(
            write_figures(
                folder,
                "normal_tail",
                module,
                FIGURES,
                REPORTS / "gp-four-forms/start.css",
            )
        )
