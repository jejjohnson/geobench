"""The figures of a page of chapter 10: one module for the page, and one HTML file a figure."""

from pathlib import Path

import numpy as np

from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("normals",),
    REPORTS / "gp-linear-observations/linear.js": ("erf",),
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("quantile", "upright", "arrows"),
    REPORTS / "xev-iberia-together/together.js": ("nearest",),
}


def thin(values, digits=4):
    """Nested numbers with so many digits that count."""
    if isinstance(values, dict):
        return {k: thin(v, digits) for k, v in values.items()}
    if isinstance(values, (list, tuple, np.ndarray)):
        return [thin(v, digits) for v in values]
    if isinstance(values, (float, np.floating)):
        return float(f"{values:.{digits}g}") if np.isfinite(values) else None
    return values


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and the same figures for the browser of the docs."""
    print(
        write_page(
            HERE,
            name,
            f"ftm_{name}.md",
            REPORTS.parent / "docs/apps/browser/data" / bench,
            figures,
            data,
            drawing=[REPORTS / "xev-iberia-drivers/drivers.js", REPORTS / "xev-seven-cases/panels.js", HERE / f"{name}.js"],
            borrowed=BORROWED,
        )
    )
