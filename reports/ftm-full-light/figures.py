"""The figures of a page of chapter 9: one module for the page, and one HTML file a
figure."""

import json

import numpy as np
from air import HERE

from geobench.tutorials.pages import write_page


REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet", "rules"),
    REPORTS / "xev-seville-hottest-day/seville.js": ("upright", "arrows"),
}


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def thin(values, digits=4):
    """Nested numbers with so many digits that count."""
    if isinstance(values, dict):
        return {k: thin(v, digits) for k, v in values.items()}
    if isinstance(values, (list, tuple, np.ndarray)):
        return [thin(v, digits) for v in values]
    return (
        float(f"{values:.{digits}g}")
        if isinstance(values, (float, np.floating))
        else values
    )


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
        drawing=[REPORTS / "ftm-beer-lambert/light.js", HERE / f"{name}.js"],
        borrowed=BORROWED,
    )
