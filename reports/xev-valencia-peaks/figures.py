"""The figures of a page of chapter 5: one module for the page, and one HTML file a figure."""

from peaks import CONFIG, HERE, line_of, rain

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
    REPORTS / "xev-seville-hottest-day/seville.js": (
        "decades",
        "upright",
        "arrows",
        "quantile",
    ),
    REPORTS / "xev-three-tails/laws.js": ("inBox",),
}


def record():
    """Every day of rain in tenths of a millimetre, −999 where there is none, the line, and the first and the last year."""
    days = rain()
    return dict(
        years=CONFIG["years"],
        line=line_of(days),
        rain=pack(days.values, scale=10, missing=-999),
    )


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if CONFIG["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        page,
        [HERE / "peaks.js", HERE / f"{name}.js"],
        BORROWED,
    )
    module = with_data(module, data)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, module, figures, style))
