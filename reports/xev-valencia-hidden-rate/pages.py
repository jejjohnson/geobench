"""The figures of a page of this chapter: one module for the page, and one HTML file a figure."""

import numpy as np
from hidden import HERE
from rain import CONFIG as RAIN

from geobench.tutorials.figures import (
    figure_module,
    rounded,
    with_data,
    write_figures,
)


REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("normals",),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-dust-gaps/dust.js": ("dice",),
    REPORTS / "xev-valencia-rain-drivers/drivers.js": ("MONTH", "rows"),
}


def weeks(windows, rain, columns, digits=3):
    """The rain of some weeks, with the columns of a fit for the same days. A window is a name, its first day, and the day after its last."""
    out = []
    for name, start, end in windows:
        inside = (rain.index >= start) & (rain.index < end)
        out.append(
            dict(
                name=name,
                start=start,
                rain=rounded(rain[inside], 1),
                **{k: rounded(np.array(v)[inside], digits) for k, v in columns.items()},
            )
        )
    return out


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if RAIN["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        page,
        [HERE / "hidden.js", HERE / f"{name}.js"],
        BORROWED,
    )
    module = with_data(module, dict(wet=RAIN["wet"], **data))
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, module, figures, style))
