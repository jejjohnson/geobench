"""The figures of a page of chapter 16: one module for the page, and one HTML file a figure."""

import numpy as np
from quakes import CONFIG, HERE, START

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
}


def packed(times):
    """Times in days, to a hundred-thousandth: less than a second."""
    return pack(np.asarray(times), "i4", scale=1e5)


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if CONFIG["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        page,
        [HERE / "quakes.js", HERE / f"{name}.js"],
        BORROWED,
    )
    data = dict(start=START.strftime("%Y-%m-%d"), days=CONFIG["days"], **data)
    module = with_data(module, data)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, module, figures, style))
