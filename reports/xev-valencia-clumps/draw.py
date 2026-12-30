"""The figures of the page on the extremal index, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-valencia-clumps/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/extremal_index.mjs`, the module with every figure that pyrox's
page loads (`docs/xtreme/figures/extremal_index.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the
bench `valencia-clumps` in the browser.
"""

import json
from pathlib import Path

from geobench.tutorials.figures import (
    figure_module,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
REPORTS = HERE.parent
CONFIG = read_settings(__file__)
SHARED = read_settings(HERE / "clumps.py")
FIT = read_settings(HERE / "fit.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/valencia-clumps"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "xev-seville-block-maxima/blocks.js": ("inBox",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("upright", "arrows"),
}
FIGURES = {
    "chain": "The same days, with more or less memory",
    "year": "How often does a year stay below?",
    "layers": "Weather, season and climate all make clumps",
    "heights": "The extremal index against the height of the line",
    "known": "Can a known extremal index be found?",
}


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    judged = json.loads((HERE / "fits/judged.json").read_text())
    return dict(
        chain=CONFIG["chain"] | dict(share=SHARED["share"]),
        start=CONFIG["start"],
        year={
            k: {name: rounded(v, 5) for name, v in o["year"].items()}
            for k, o in fit.items()
        },
        lines={
            k: {
                line: {
                    part: {way: round(v, 3) for way, v in told[part].items()}
                    for part in ("seen", "forget")
                }
                for line, told in o["lines"].items()
            }
            for k, o in fit.items()
        },
        heights={
            k: [
                dict(share=float(share)) | {n: round(v, 3) for n, v in told.items()}
                for share, told in o["heights"].items()
            ]
            for k, o in fit.items()
        },
        known={
            theta: {
                way: dict(mean=round(v["mean"], 3), spread=rounded(v["spread"], 3))
                for way, v in told.items()
            }
            for theta, told in judged.items()
        },
    )


if __name__ == "__main__":
    if (SHARED["share"], FIT["together"]) != (0.99, 11):
        raise ValueError(
            "the figures, and the page around them, are written for the 99th percentile and blocks of 11 years"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_extremal_index.md",
        [HERE / "clumps.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder,
            "extremal_index",
            module,
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
        print(sizes)
