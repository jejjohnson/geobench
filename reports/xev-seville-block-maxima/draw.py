"""The figures of the page on what to keep of Seville's record, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-seville-block-maxima/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/block_maxima.mjs`, the module with every figure that pyrox's
page loads (`docs/xtreme/figures/block_maxima.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`seville-block-maxima` in the browser.
"""

import json
from pathlib import Path

import pandas as pd
from maxima import CONFIG as KEPT
from maxima import SEVILLE, load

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
BROWSER = REPORTS.parent / "docs/apps/browser/data/seville-block-maxima"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    SEVILLE / "seville.js": ("decades", "upright", "arrows", "reduced", "density"),
}
FIGURES = {
    "record": "Four things to keep of 72 years in Seville",
    "season": "One hot season, day by day",
    "lengths": "Blocks of a week, a month, a season and a year",
    "seasons": "A law for each season",
    "more": "One to ten values a year",
    "levels": "The law of the hottest day, from more than the hottest day",
    "gaps": "What missing days do to a maximum",
}


def figure_data():
    fit, asked = (
        json.loads((HERE / "fits/fit.json").read_text()),
        read_settings(HERE / "fit.py"),
    )
    start = pd.Timestamp(f"{fit['first']}-01-01")
    highs = load().to_series().reindex(pd.date_range(start, f"{fit['last']}-12-31"))

    def places(days):
        """Days since the first one."""
        return [int((pd.Timestamp(d) - start).days) for d in days]

    return dict(
        first=fit["first"],
        last=fit["last"],
        days=fit["size"],
        highs=pack(highs, scale=10, missing=-999),
        apart=KEPT["apart"],
        shown=asked["shown"],
        period=asked["period"],
        periods=rounded(fit["periods"], 3),
        seen=fit["seen"],
        blocks={
            k: dict(
                count=b["count"],
                best=rounded(b["best"], 4),
                level=round(b["level"], 2),
                typical=round(b["typical"], 2),
                low=b["low"],
                bars=b["bars"],
            )
            for k, b in fit["blocks"].items()
        },
        seasons={
            k: dict(
                at=places(s["days"]),
                maxima=rounded(s["maxima"], 1),
                curve=rounded(s["curve"], 2),
            )
            for k, s in fit["seasons"].items()
            if k != "together"
        },
        kept={
            k: dict(
                at=[places(row) for row in fit[k]["at"]],
                values=rounded(fit[k]["values"], 1),
                fits=[
                    {q: rounded(row[q], 2) for q in ("level", "typical", "curve")}
                    for row in fit[k]["fits"]
                ],
            )
            for k in ("days", "spells")
        },
        gaps={k: rounded(fit["gaps"][k], 4) for k in ("lengths", "shares")},
    )


if __name__ == "__main__":
    asked = read_settings(HERE / "fit.py")
    if asked["inside"] != 0.9:
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_block_maxima.md",
        [HERE / "blocks.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        print(
            write_figures(
                folder,
                "block_maxima",
                module,
                FIGURES,
                REPORTS / "gp-four-forms/start.css",
            )
        )
