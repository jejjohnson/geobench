"""The figures of the pages on Iberia: the map and the small tools are those of chapter 7."""

from figures import BROWSER, REPORTS
from laws import CONFIG as LAWS
from moving import HERE

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


DRIVERS = REPORTS / "xev-iberia-drivers"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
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


def grid_of_cells(where):
    """Where the cells are, as `chart` in `drivers.js` reads them."""
    south, west = where.latitude.min(), where.longitude.min()
    return dict(
        corner=[float(south), float(west)],
        row=pack(where.latitude, "u1", scale=4, zero=south),
        column=pack(where.longitude, "u1", scale=4, zero=west),
        places=read_settings(__file__)["places"],
    )


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    if LAWS["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    drawing = [DRIVERS / "drivers.js", HERE / f"{name}.js"]
    module = figure_module(REPORTS / "gp-four-forms/start.js", page, drawing, BORROWED)
    style = REPORTS / "gp-four-forms/start.css"
    (HERE / "html").mkdir(exist_ok=True)
    for folder in (HERE / "html" / name, BROWSER / bench):
        print(write_figures(folder, name, with_data(module, data), figures, style))
