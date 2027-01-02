"""The figures of a page of chapter 35: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.digits import thin  # noqa: F401
from geobench.tutorials.figures import pack  # noqa: F401
from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
# the figures of chapter 13, and not the module of chapter 11 that has the same name
sys.path.insert(0, str(REPORTS / "ftm-advanced-filters"))

from figures import BORROWED, BROWSER, packed, photo  # noqa: F401


sys.path.pop(0)


def fit(name, folder=HERE / "fits"):
    """The numbers of `<name>.json`, one of the fits if no folder is named."""
    return json.loads((folder / f"{name}.json").read_text())


def coarse(values, step, take=np.mean):
    """A map with `step` times fewer rows and columns."""
    rows, columns = (n // step * step for n in values.shape)
    blocks = values[:rows, :columns].reshape(rows // step, step, columns // step, step)
    return take(blocks, axis=(1, 3))


KIT = (REPORTS / "ftm-persistency/looks.js", REPORTS / "ftm-populations/leaks.js")


def draw(name, bench, figures, data, kit=KIT):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each
    figure; and the same for the page of the bench in the browser of the docs. `kit` are
    the drawings of other chapters that the page needs on top of the usual ones."""
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        data,
        drawing=[
            REPORTS / "ftm-beer-lambert/light.js",
            REPORTS / "ftm-matched-filter/maps.js",
            REPORTS / "ftm-advanced-filters/kit.js",
            *kit,
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED | {REPORTS / "xev-permian-looks/shared.js": ("phi",)},
    )
