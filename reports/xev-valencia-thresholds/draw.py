"""The figures of the page on thresholds, from the days and the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-valencia-thresholds/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/thresholds.mjs`, the module with every figure that pyrox's page
loads (`docs/xtreme/figures/thresholds.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`valencia-thresholds` in the browser.
"""

import json
from pathlib import Path

from thresholds import CONFIG as SHARED
from thresholds import rain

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
FIT = read_settings(HERE / "fit.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/valencia-thresholds"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-block-maxima/blocks.js": ("inBox",),
    REPORTS / "xev-seville-hottest-day/seville.js": (
        "decades",
        "quantile",
        "upright",
        "arrows",
    ),
}
FIGURES = {
    "record": "88 years of rain in València, and what to keep of them",
    "heaps": "The same percentile of all days and of the wet days",
    "season": "A line that knows the date",
    "rolling": "A line that follows the weather",
    "months": "Does each month pass its own level as often as it should?",
}
SEASONS = ("winter", "winter", *3 * ("spring",), *3 * ("summer",), *3 * ("autumn",))


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    months = fit["months"]
    return dict(
        years=SHARED["years"],
        rain=pack(rain().values, scale=10, missing=-999),
        wet=SHARED["wet"],
        share=SHARED["share"],
        fewest=SHARED["fewest"],
        around=SHARED["around"],
        large=FIT["large"],
        many_large=fit["kept"]["constant"]["large"],
        start=CONFIG["start"],
        view=CONFIG["view"],
        windows=CONFIG["windows"],
        dates=dict(
            seasons=[round(fit["by_season"][s], 2) for s in (*SEASONS, "winter")],
            months=rounded(fit["by_month"], 2),
            dates=rounded(fit["by_date"]["dates"], 2),
            smooth=rounded(fit["by_date"]["smooth"], 2),
        ),
        months=dict(
            each=FIT["each"],
            expected=months["expected"],
            chance=months["chance"],
            **{
                k: dict(
                    levels=rounded([v[0] for v in months[k]["levels"]], 1),
                    passed=months[k]["passed"],
                )
                for k in ("constant", "monthly")
            },
        ),
    )


if __name__ == "__main__":
    if (SHARED["inside"], SHARED["share"]) != (0.9, 0.99):
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range and the 99th percentile"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_thresholds.md",
        [HERE / "lines.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder, "thresholds", module, FIGURES, REPORTS / "gp-four-forms/start.css"
        )
        print(sizes)
