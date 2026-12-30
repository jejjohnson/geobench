"""The figures of the page on quantile-regression thresholds, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-iberia-moving-line/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/quantile_regression.mjs`, the module with every figure that
pyrox's page loads (`docs/xtreme/figures/quantile_regression.mjs`). The same files go to `docs/apps/browser/data/`, for
the page of the bench `iberia-moving-line` in the browser.
"""

import json
from pathlib import Path

import numpy as np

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
CONFIG = read_settings(__file__)
SHARED = read_settings(HERE / "line.py")
JUDGE = read_settings(HERE / "judge.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/iberia-moving-line"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("arrows",),
}
FIGURES = {
    "record": "A line that moves, and the days above it",
    "tilt": "Find the line by hand",
    "season": "Which months have the days above the line",
    "map": "The rise of the hot days in Iberia",
    "known": "Is today's level right?",
}


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    judged = json.loads((HERE / "fits/judged.json").read_text())
    kept = np.load(HERE / "fits/slopes.npz")
    lat, lon = kept["latitude"], kept["longitude"]
    return dict(
        first=fit["years"][0],
        nyears=len(kept["summers"]),
        days=fit["days_a_summer"],
        expected=(1 - SHARED["share"]) * fit["days_a_summer"],
        start=CONFIG["start"],
        summers=pack(kept["summers"], scale=100),
        lines={
            k: dict(
                line=rounded(v["line"], 2),
                a_year={d: round(n, 2) for d, n in v["a_year"].items()},
            )
            for k, v in fit["lines"].items()
        },
        months={k: v["months"] for k, v in fit["whole_year"].items()},
        cell=fit["cell"],
        corner=[lat.min(), lon.min()],
        row=pack(lat, "u1", scale=4, zero=lat.min()),
        column=pack(lon, "u1", scale=4, zero=lon.min()),
        map={k: pack(kept[k], scale=1000) for k in ("line", "middle")},
        truth=round(judged["truth"], 2),
        known={
            k: dict(
                mean=round(v["mean"], 2),
                spread=rounded(v["spread"], 2),
                inside=round(v["inside"], 3),
            )
            for k, v in judged["level"].items()
        },
    )


if __name__ == "__main__":
    if (SHARED["share"], SHARED["period"], JUDGE["bend"]) != (0.95, 100, 1975):
        raise ValueError(
            "the figures, and the page around them, are written for the 95th percentile, 100 years and a warming since 1975"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_quantile_regression.md",
        [HERE / "moving.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder,
            "quantile_regression",
            module,
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
        print(sizes)
