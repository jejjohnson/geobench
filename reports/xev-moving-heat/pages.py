"""The figures of a page of chapter 8: one module for the page, and one HTML file a figure. The parts are those of chapter 4."""

from figures import BORROWED, BROWSER, REPORTS, days_since_first, packed_days
from laws import CONFIG, seville
from moving import HERE

from geobench.tutorials.figures import figure_module, rounded, with_data, write_figures


def record():
    """The record, as the standard plot of yearly maxima wants it."""
    top = seville()
    return dict(
        first=int(top.index[0].year),
        maxima=rounded(top.to_numpy(), 1),
        at=days_since_first(top.index),
        highs=packed_days(),
        period=CONFIG["period"],
    )


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if CONFIG["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    drawing = [
        REPORTS / "xev-three-tails/laws.js",
        REPORTS / "xev-seville-fits/fits.js",
        HERE / "moving.js",
        HERE / f"{name}.js",
    ]
    module = figure_module(REPORTS / "gp-four-forms/start.js", page, drawing, BORROWED)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, with_data(module, data), figures, style))
