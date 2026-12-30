"""The figures of a page of chapter 10: one module for the page, and one HTML file a figure. The parts are those of chapters 4, 6 and 8."""

from figures import BORROWED, BROWSER, REPORTS
from laws import CONFIG as LAWS
from walk import HERE

from geobench.tutorials.figures import figure_module, with_data, write_figures


SHARED = (
    REPORTS / "xev-three-tails/laws.js",
    REPORTS / "xev-seville-fits/fits.js",
    REPORTS / "xev-moving-heat/moving.js",
    HERE / "walk.js",
)


def draw(name, page, bench, figures, data, shared=SHARED, borrowed=BORROWED):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if LAWS["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    drawing = [*shared, HERE / f"{name}.js"]
    module = figure_module(REPORTS / "gp-four-forms/start.js", page, drawing, borrowed)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, with_data(module, data), figures, style))
