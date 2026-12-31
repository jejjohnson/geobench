"""The figures of a page of chapter 24: one module for the page, and one HTML file a figure."""

from pathlib import Path

import numpy as np

from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
CONFIG = read_settings(__file__)
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("quantile", "upright", "arrows"),
    REPORTS / "xev-moving-heat/moving.js": ("band", "middle", "yearAxis"),
    REPORTS / "xev-iberia-together/together.js": ("nearest",),
    REPORTS / "xev-iberia-cube/cube.js": ("onLine", "field"),
}


def grid(latitude, longitude, places):
    """Where the cells are, as `chart` of chapter 7 reads them."""
    return dict(
        corner=[float(latitude.min()), float(longitude.min())],
        row=pack(latitude, "u1", scale=4, zero=latitude.min()),
        column=pack(longitude, "u1", scale=4, zero=longitude.min()),
        places=CONFIG[places],
    )


def thin(values, digits=4):
    """Nested numbers with so many digits that count, which keeps a small chance and a long period alike readable."""
    if isinstance(values, dict):
        return {k: thin(v, digits) for k, v in values.items()}
    if isinstance(values, (list, tuple, np.ndarray)):
        return [thin(v, digits) for v in values]
    if isinstance(values, (float, np.floating)):
        return float(f"{values:.{digits}g}") if np.isfinite(values) else None
    return values


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and the same figures for the browser of the docs."""
    print(
        write_page(
            HERE,
            name,
            f"xev_{name}.md",
            REPORTS.parent / "docs/apps/browser/data" / bench,
            figures,
            data,
            drawing=[REPORTS / "xev-iberia-drivers/drivers.js", HERE / "panels.js", HERE / f"{name}.js"],
            borrowed=BORROWED,
        )
    )
