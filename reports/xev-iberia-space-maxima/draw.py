"""The figures of the page on maxima in space, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-iberia-space-maxima/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/space_maxima.mjs`, the module with every figure that pyrox's
page loads (`docs/xtreme/figures/space_maxima.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`iberia-space-maxima` in the browser.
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
SHARED = read_settings(HERE / "iberia.py")
FIT = read_settings(HERE / "fit.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/iberia-space-maxima"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-hottest-day/seville.js": (
        "degrees",
        "decades",
        "arrows",
        "levelOf",
    ),
}
FIGURES = {
    "record": "76 years of maps, and the hottest day of each year",
    "blocks": "Blocks of cells, and where their borders are",
    "size": "The hottest day in a block, as the block grows",
    "neighbours": "Which places have their extreme years together",
    "somewhere": "How much of Iberia passes its own level",
    "windows": "A window of a year that slides",
}


def figure_data():
    fit, kept = (
        json.loads((HERE / "fits/fit.json").read_text()),
        np.load(HERE / "fits/maxima.npz"),
    )
    lat, lon = kept["latitude"], kept["longitude"]
    minus_shape, location, scale = kept["laws"].T  # SciPy's order
    first = np.datetime64(f"{fit['first']}-01-01")
    start, end = (np.datetime64(f"{y}-01-01") for y in CONFIG["shown"])
    return dict(
        first=fit["first"],
        last=fit["last"],
        corner=[lat.min(), lon.min()],
        row=pack(lat, "u1", scale=4, zero=lat.min()),
        column=pack(lon, "u1", scale=4, zero=lon.min()),
        maxima=pack(kept["maxima"], scale=100),
        laws=pack(np.column_stack([location, scale, -minus_shape]), "f4"),
        everywhere=pack(kept["everywhere"], scale=10),
        places=FIT["places"],
        period=SHARED["period"],
        sides=FIT["sides"],
        sizes={
            place: [
                {k: rounded(row[k], 2) for k in ("level", "typical")} for row in rows
            ]
            for place, rows in fit["sizes"].items()
        },
        slide=dict(
            start=str(start),
            window=FIT["window"],
            days=pack(
                kept["here"][(start - first).astype(int) : (end - first).astype(int)],
                scale=100,
            ),
        ),
    )


if __name__ == "__main__":
    if SHARED["inside"] != 0.9:
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_space_maxima.md",
        [HERE / "space.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        print(
            write_figures(
                folder,
                "space_maxima",
                module,
                FIGURES,
                REPORTS / "gp-four-forms/start.css",
            )
        )
