"""The figures of a page of chapter 11: one module for the page, and one HTML file a figure."""

import json

import numpy as np
from gas import HERE

from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page


REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet", "rules"),
    REPORTS / "xev-seville-hottest-day/seville.js": ("upright", "arrows"),
}


def fit(name):
    """The numbers of `fits/<name>.json` and the maps of `fits/<name>.npz`."""
    return json.loads((HERE / f"fits/{name}.json").read_text()), dict(
        np.load(HERE / f"fits/{name}.npz")
    )


def flat(maps, kind, scale):
    """Maps for the browser, rows from the bottom up; what doesn't fit into the numbers of this kind is cut."""
    most = np.iinfo(kind).max
    low = 0 if kind.startswith("u") else -most
    return pack(
        np.clip(maps[..., ::-1, :], low / scale, most / scale), kind, scale=scale
    )


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each figure; and the same for the
    page of the bench in the browser of the docs."""
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        data,
        drawing=[
            REPORTS / "ftm-beer-lambert/light.js",
            HERE / "maps.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
