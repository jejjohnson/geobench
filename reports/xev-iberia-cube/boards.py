"""The figures of a page of chapter 23: one module for the page, and one HTML file a figure. The drawing code of the maps is that of chapter 7."""

from types import SimpleNamespace

import numpy as np
from cube import HERE
from figures import BROWSER, REPORTS
from maps import BORROWED, DRIVERS, grid_of_cells

from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SPACE = REPORTS / "xev-spatial-fields/spatial.js"
CURVES = REPORTS / "xev-moving-heat/moving.js"


def land(latitude=None, longitude=None):
    """Some cells as the maps read them, with the places that have a name: those of the cube, unless others are given."""
    if latitude is None:
        with np.load(HERE / "fits/extract.npz") as f:
            latitude, longitude = f["latitude"], f["longitude"]
    where = SimpleNamespace(latitude=latitude, longitude=longitude)
    return grid_of_cells(where) | dict(places=CONFIG["places"])


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and the same figures for the browser of the docs."""
    print(
        write_page(
            HERE,
            name,
            f"xev_{name}.md",
            BROWSER / bench,
            figures,
            data,
            drawing=[DRIVERS / "drivers.js", HERE / "cube.js", HERE / f"{name}.js"],
            borrowed=BORROWED
            | {
                CURVES: ("band", "middle", "yearAxis"),
                SPACE: ("inLogs", "spot"),
            },
        )
    )
