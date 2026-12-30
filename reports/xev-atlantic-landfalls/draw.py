"""The figures of the page on the homogeneous Poisson process, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-atlantic-landfalls/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/homogeneous_poisson.mjs`, the module with every figure that
pyrox's page loads (`docs/xtreme/figures/homogeneous_poisson.mjs`). The same files go to `docs/apps/browser/data/`, for
the page of the bench `atlantic-landfalls` in the browser.
"""

import json
from pathlib import Path

import pandas as pd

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
BROWSER = REPORTS.parent / "docs/apps/browser/data/atlantic-landfalls"
BORROWED = {
    REPORTS / "gp-dust-gaps/dust.js": ("dice",),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "xev-seville-block-maxima/blocks.js": ("inBox",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("decades", "upright", "arrows"),
}
FIGURES = {
    "record": "Hurricanes that reached the United States, season by season",
    "counts": "Hurricanes in a season, and what a constant rate expects",
    "gaps": "The time from one hurricane to the next, on two clocks",
    "again": "More records of 126 years with the same rate",
}


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    storms = pd.read_csv(HERE / "data/landfalls.csv").fillna("")
    storms["time"] = storms.time.str[:10]
    said = {}
    for kind in ("all", "major"):
        one = fit[kind]
        clocks = {
            k: dict(values=rounded(g["values"], 3)) for k, g in one["gaps"].items()
        }
        kept = {k: one[k] for k in ("events", "years", "seasons_with")}
        wait = one["longest"]
        longest = dict(years=wait["years"], first=wait["first"], last=wait["last"])
        said[kind] = kept | dict(gaps=clocks, longest=longest)
    return dict(
        seasons=read_settings(HERE / "fetch_data.py")["seasons"],
        major=read_settings(HERE / "storms.py")["major"],
        storms=storms[["time", "season", "name", "wind"]].to_dict("records"),
        fit=said,
        shown=CONFIG["shown"],
        seed=CONFIG["seed"],
    )


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_homogeneous_poisson.md",
        [HERE / "hurricanes.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder,
            "homogeneous_poisson",
            module,
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
        print(sizes)
