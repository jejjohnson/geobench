"""The figures of a page of chapter 14: one module for the page, and one HTML file a figure. The map of Iberia is that of chapter 8, and its drawing code that of chapter 12."""

from figures import BROWSER, REPORTS
from iberia import cells
from maps import BORROWED, DRIVERS, grid_of_cells
from together import CONFIG as TOGETHER, HERE, YEARS, stations

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page


LAWS = REPORTS / "xev-three-tails/laws.js"
CURVES = REPORTS / "xev-moving-heat/moving.js"


def network():
    """Where the stations are, the classes of distances, and the outline of the land."""
    where = stations()
    return dict(
        names=where.name.tolist(),
        lat=rounded(where.lat.astype(float), 3),
        lon=rounded(where.lon.astype(float), 3),
        first=int(YEARS[0]),
        span=len(YEARS),
        bins=TOGETHER["bins"],
        map=grid_of_cells(cells()),
    )


def draw(name, bench, figures, data, mapped=True):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and the same figures for the browser of the docs."""
    shared = [DRIVERS / "drivers.js"]
    if mapped:
        shared.append(REPORTS / "xev-iberia-stations/network.js")
    print(
        write_page(
            HERE,
            name,
            f"xev_{name}.md",
            BROWSER / bench,
            figures,
            data,
            drawing=[*shared, HERE / "together.js", HERE / f"{name}.js"],
            borrowed=BORROWED
            | {
                CURVES: ("band", "middle", "yearAxis"),
                LAWS: ("flat", "yearTicks", "ranked"),
            },
        )
    )
