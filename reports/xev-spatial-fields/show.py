"""The figures of a page of chapter 13: one module for the page, and one HTML file a figure. The map of the stations is that of chapter 12, and the map of the cells that of chapter 7."""

from fields import HERE
from figures import BROWSER, REPORTS
from maps import BORROWED, DRIVERS

from geobench.tutorials.pages import write_page


NETWORK = REPORTS / "xev-iberia-stations/network.js"


def show(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and the same figures for the browser of the docs."""
    print(
        write_page(
            HERE,
            name,
            page,
            BROWSER / bench,
            figures,
            data,
            drawing=[DRIVERS / "drivers.js", NETWORK, HERE / "spatial.js", HERE / f"{name}.js"],
            borrowed=BORROWED
            | {
                REPORTS / "xev-moving-heat/moving.js": ("band", "middle", "yearAxis"),
                REPORTS / "xev-three-tails/laws.js": ("flat", "yearTicks", "ranked"),
            },
        )
    )
