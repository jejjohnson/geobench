"""What the figures of the four pages share: the country in larger squares, and the page writer."""

import json

import numpy as np
from fires import CONFIG, HERE, SIDE
from scipy.stats import norm

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.pages import write_page


REPORTS = HERE.parent


class Country:
    """The land in squares that a phone can draw, and values of the small cells put into them."""

    def __init__(self, land):
        self.land, self.side = land, CONFIG["drawn"]
        at = np.floor((land.middle - land.low) / self.side).astype(int)
        self.at, self.which = np.unique(at, axis=0, return_inverse=True)
        self.which = self.which.ravel()
        self.area = np.bincount(self.which, land.area)

    def total(self, values):
        """The sum of the small cells."""
        return np.bincount(self.which, values)

    def mean(self, values):
        """The mean over the land."""
        return self.total(values * self.land.area) / self.area

    def data(self):
        rim = json.loads((HERE / "data/border.json").read_text())
        return dict(
            row=pack(self.at[:, 1], "u1"),
            column=pack(self.at[:, 0], "u1"),
            side=self.side,
            low=rounded(self.land.low, 1),
            towns={k: list(v) for k, v in CONFIG["towns"].items()},
            rim=[rounded(r, 1) for r in rim],
        )


def dots(places):
    """Places to 100 m, for `places` in the figures."""
    return pack(np.asarray(places), "i2", scale=10)


def show(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and the same figures for the browser of the docs."""
    print(
        write_page(
            HERE,
            name,
            page,
            REPORTS.parent / "docs/apps/browser/data" / bench,
            figures,
            data | dict(z90=float(norm.ppf(0.95)), z95=float(norm.ppf(0.975))),
            drawing=[HERE / "land.js", HERE / f"{name}.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": (
                    "range",
                    "spaced",
                    "choose",
                    "unpack",
                ),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
                REPORTS / "gp-ship-lane/lane.js": ("dice",),
                REPORTS / "xev-checked-events/waiting.js": ("pct",),
                REPORTS / "xev-iberia-drivers/drivers.js": ("mix",),
                REPORTS / "xev-permian-marks/flow_marks.js": ("specks",),
            },
        )
    )


__all__ = ["SIDE", "Country", "dots", "show"]
