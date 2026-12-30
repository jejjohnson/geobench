"""The figures of a page of chapter 9: one module for the page, and one HTML file a figure. The map and the small tools are those of chapter 7."""

from climates import HERE
from figures import BORROWED, BROWSER, REPORTS
from laws import CONFIG as LAWS

from geobench.tutorials.figures import figure_module, with_data, write_figures


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if LAWS["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    drawing = [
        REPORTS / "xev-iberia-drivers/drivers.js",
        HERE / "climates.js",
        HERE / f"{name}.js",
    ]
    module = figure_module(REPORTS / "gp-four-forms/start.js", page, drawing, BORROWED)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, with_data(module, data), figures, style))
