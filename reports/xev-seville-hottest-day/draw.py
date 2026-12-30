"""The figures of the page on Seville's hottest day, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-seville-hottest-day/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/hottest_day.mjs`, the module with every figure that pyrox's
page loads (`docs/xtreme/figures/hottest_day.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`seville-hottest-day` in the browser.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from seville import PRIOR, load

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
BROWSER = REPORTS.parent / "docs/apps/browser/data/seville-hottest-day"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
}
FIGURES = {
    "record": "Every day in Seville, and the hottest of each year",
    "law": "Three dials for the law of the hottest day",
    "belief": "What 72 years say about the shape of the tail",
    "levels": "How hot, how often",
    "check": "Does the law fit?",
    "growing": "The 100-year temperature, as the years came in",
}


def figure_data():
    months, top, _ = load()
    days = pd.read_csv(
        HERE / "data/noaa.csv", index_col="day", parse_dates=True
    ).highest
    days = days.reindex(
        pd.date_range(f"{top.index[0]}-01-01", f"{top.index[-1]}-12-31")
    )
    alone = months[~months.filled].loc["1965"]
    fit = json.loads((HERE / "fits/fit.json").read_text())
    with np.load(HERE / "fits/draws.npz") as file:
        draws = {k: pack(file[k], "f4") for k in ("location", "scale", "shape")}
    return dict(
        first=int(top.index[0]),
        highs=pack(days, scale=10, missing=-999),
        top=rounded(top.highest, 1),
        alone=rounded(top.alone, 1),
        alone_day=str(alone.day[alone.highest.idxmax()].date()),
        days=[str(d.date()) for d in top.day],
        draws=draws,
        shape=rounded(fit["all"]["shape"], 5),
        prior=PRIOR["shape"],
        limited=round(fit["all"]["limited"], 4),
        best=rounded(fit["best"], 4),
        check={k: rounded(fit["check"][k], 2) for k in ("fitted", "low", "high")},
        growing=rounded(fit["growing"], 2),
        later=[[one["year"], one["value"]] for one in fit["later"]],
    )


if __name__ == "__main__":
    asked = read_settings(HERE / "fit.py")
    if (asked["period"], asked["inside"]) != (100, 0.9):
        raise ValueError(
            "the figures, and the page around them, are written for the 100-year level and its 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_hottest_day.md",
        [HERE / "seville.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        print(
            write_figures(
                folder,
                "hottest_day",
                module,
                FIGURES,
                REPORTS / "gp-four-forms/start.css",
            )
        )
