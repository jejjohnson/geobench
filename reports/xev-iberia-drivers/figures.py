"""The figures of a page of chapter 7: one module for the page, and one HTML file a figure."""

import numpy as np
from laws import CONFIG, HERE
from maps import CONFIG as DATA, cells

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-hottest-day/seville.js": (
        "degrees",
        "decades",
        "quantile",
        "upright",
        "arrows",
        "reduced",
        "density",
        "above",
        "levelOf",
    ),
}


def grid_of_cells():
    """Where the cells are, as `chart` in `drivers.js` reads them."""
    lat, lon = cells()
    return dict(
        corner=[lat.min(), lon.min()],
        row=pack(lat, "u1", scale=4, zero=lat.min()),
        column=pack(lon, "u1", scale=4, zero=lon.min()),
        places=DATA["places"],
    )


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if CONFIG["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    drawing = [HERE / "drivers.js", HERE / f"{name}.js"]
    module = figure_module(REPORTS / "gp-four-forms/start.js", page, drawing, BORROWED)
    module = with_data(module, data)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, module, figures, style))
