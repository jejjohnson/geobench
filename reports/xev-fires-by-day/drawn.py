"""What the figures of the five pages share: the country with the box of the weather of each square, and the page writer."""

import numpy as np
from by_day import HERE
from maps import REPORTS, Country

from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page


OLD = REPORTS / "xev-portugal-fires"


def country(days):
    """The country as chapter 21 draws it, and which box each drawn square belongs to: the one with the most land in it."""
    place = Country(days.land)
    table = np.zeros((len(place.area), len(days.area)))
    np.add.at(table, (place.which, days.box), days.land.area)
    return place.data() | dict(box=pack(table.argmax(1), "u1"), north=[round(float(v), 1) for v in days.north], east=[round(float(v), 1) for v in days.east])


def show(name, bench, figures, data, more=None):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and the same figures for the browser of the docs. `more` are pieces of JavaScript that only this page borrows, by file."""
    print(
        write_page(
            HERE,
            name,
            f"xev_{name}.md",
            REPORTS.parent / "docs/apps/browser/data" / bench,
            figures,
            data,
            drawing=[OLD / "land.js", HERE / "days.js", HERE / f"{name}.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose", "unpack"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
                REPORTS / "gp-ship-lane/lane.js": ("dice",),
                REPORTS / "xev-checked-events/waiting.js": ("pct",),
                REPORTS / "xev-iberia-drivers/drivers.js": ("mix",),
                REPORTS / "xev-permian-marks/flow_marks.js": ("specks",),
            }
            | (more or {}),
        )
    )
