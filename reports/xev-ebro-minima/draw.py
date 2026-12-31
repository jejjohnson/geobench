"""The figures of the page on minima, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-ebro-minima/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/minima.mjs`, the module with every figure that pyrox's page
loads (`docs/xtreme/figures/minima.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`ebro-minima` in the browser.
"""

import json
from pathlib import Path

import pandas as pd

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
FIT = read_settings(HERE / "fit.py")
SHARED = read_settings(HERE / "minima.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/ebro-minima"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-block-maxima/blocks.js": ("inBox",),
    REPORTS / "xev-seville-hottest-day/seville.js": (
        "date",
        "decades",
        "upright",
        "arrows",
        "reduced",
        "density",
    ),
}
FIGURES = {
    "record": "75 winters of nights and a century of river in Zaragoza",
    "mirror": "The coldest nights, and the same numbers with their sign flipped",
    "cut": "Where to cut the year",
    "levels": "The coldest night of the winter, and its return levels",
    "floor": "Three laws for the lowest flow of the year",
}


def series(name, scale):
    """A daily record as the figure reads it, with its first day."""
    table = pd.read_csv(
        HERE / f"data/{name}.csv", index_col="day", parse_dates=True
    ).iloc[:, 0]
    table = table[table != 0] if name == "river" else table  # a slip of 1931
    table = table.reindex(pd.date_range(table.index[0], table.index[-1]))
    return dict(
        first=str(table.index[0].date()), series=pack(table, scale=scale, missing=-999)
    )


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    nights, flow = fit["nights"], fit["river"]
    return dict(
        periods=rounded(fit["periods"], 3),
        cuts=fit["cuts"],
        near=FIT["near"],
        halves=FIT["halves"],
        span=SHARED["days"],
        nights=dict(
            series("nights", 10),
            years=nights["years"],
            values=nights["values"],
            days=nights["days"],
            best=rounded(nights["best"], 4),
            forgot=dict(
                best=rounded(nights["forgot"]["best"], 4),
                levels=nights["forgot"]["levels"],
                flipped=nights["forgot"]["flipped"],
            ),
            curve=rounded(nights["curve"], 2),
            halves=[dict(curve=rounded(h["curve"], 2)) for h in nights["halves"]],
        ),
        river=dict(
            series("river", 5),
            years=flow["years"],
            values=rounded(flow["values"], 1),
            days=flow["days"],
            spans={
                k: dict(
                    years=SHARED["spans"][k],
                    values=rounded(m["values"], 1),
                    below=round(m["laws"]["plain"]["below"], 3),
                    laws={q: rounded(v["curve"], 2) for q, v in m["laws"].items()},
                )
                for k, m in flow["spans"].items()
                if k in SHARED["spans"]
            },
        ),
    )


if __name__ == "__main__":
    if (SHARED["inside"], SHARED["period"]) != (0.9, 100):
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range and 100 years"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_minima.md",
        [HERE / "ebro.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder, "minima", module, FIGURES, REPORTS / "gp-four-forms/start.css"
        )
        print(sizes)
