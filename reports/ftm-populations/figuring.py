"""The figures of a page of chapter 28: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

from geobench.tutorials.digits import thin  # noqa: F401
from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
# the figures of chapter 13, and not the module of chapter 11 that has the same name
sys.path.insert(0, str(REPORTS / "ftm-advanced-filters"))

from figures import BORROWED, BROWSER, packed  # noqa: F401


sys.path.pop(0)


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each
    figure; and the same for the page of the bench in the browser of the docs."""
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
            REPORTS / "ftm-persistency/looks.js",
            HERE / "leaks.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED | {REPORTS / "xev-permian-looks/shared.js": ("phi",)},
    )
