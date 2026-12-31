"""The figures of a page of chapter 4: one module for the page, and one HTML file a figure."""

import pandas as pd
from laws import CONFIG, HERE, SEVILLE

from geobench.tutorials.figures import (
    figure_module,
    pack,
    with_data,
    write_figures,
)


REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    SEVILLE / "seville.js": (
        "decades",
        "upright",
        "arrows",
        "reduced",
        "density",
        "above",
        "levelOf",
    ),
}


def days_since_first(days):
    """Whole days since the first of January of the first year."""
    start = pd.Timestamp(f"{days[0].year}-01-01")
    return [int((day - start).days) for day in days]


def packed_days():
    """Every day of Seville in tenths of a degree, and −999 where there is none."""
    table = pd.read_csv(SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True)
    first = table.index[0].year
    every = pd.date_range(f"{first}-01-01", f"{CONFIG['last']}-12-31")
    return pack(table.highest.reindex(every), scale=10, missing=-999)


def draw(name, page, bench, figures, data):
    """Write `html/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if CONFIG["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        page,
        [HERE / "laws.js", HERE / f"{name}.js"],
        BORROWED,
    )
    module = with_data(module, data)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, module, figures, style))
