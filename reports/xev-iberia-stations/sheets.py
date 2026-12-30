"""The figures of a page of chapter 12: one module for the page, and one HTML file a figure. The map of Iberia is that of chapter 8."""

import numpy as np
from figures import BROWSER, REPORTS
from maps import BORROWED, DRIVERS, grid_of_cells
from network import CONFIG as NETWORK, HERE, stations

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LAWS = REPORTS / "xev-three-tails/laws.js"
CURVES = REPORTS / "xev-moving-heat/moving.js"


class Cells:
    """Where the cells of the map are."""

    def __init__(self):
        with np.load(REPORTS / "xev-iberia-space-maxima/fits/maxima.npz") as f:
            self.latitude, self.longitude = f["latitude"], f["longitude"]


def short(name):
    """A station's name as people write it."""
    if name in CONFIG["names"]:
        return CONFIG["names"][name]
    for word in CONFIG["dropped"]:
        name = name.replace(word, "")
    small = {"De", "Del", "La", "Las", "Los", "El", "D'"}
    words = name.strip(" ,-").title().split()
    words = [w.lower() if i and w in small else w for i, w in enumerate(words)]
    return " ".join(words).replace("'S", "'s")


def network():
    """The numbers that both pages need: where the stations are, and the outline of the land."""
    where, years, _ = stations()
    names = [short(n) for n in where.name]
    if len(set(names)) < len(names):
        raise ValueError(f"two stations with one name: {sorted(names)}")
    return dict(
        names=names,
        lat=rounded(where.lat, 3),
        lon=rounded(where.lon, 3),
        count=where.years.tolist(),
        first=int(years[0]),
        span=len(years),
        map=grid_of_cells(Cells()),
    )


def exact(curves, levels):
    """Curves of return levels, saved in tenths of a mm, with the level that the page quotes in hundredths, so that figure and text round alike."""
    at = NETWORK["periods"].index(NETWORK["period"])
    return [
        [*c[:at], [round(v, 2) for v in q], *c[at + 1 :]]
        for c, q in zip(curves, levels, strict=True)
    ]


def draw(name, page, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which pyrox's page loads, and the same figures for the browser of the docs."""
    print(
        write_page(
            HERE,
            name,
            page,
            BROWSER / bench,
            figures,
            data,
            drawing=[DRIVERS / "drivers.js", HERE / "network.js", HERE / f"{name}.js"],
            borrowed=BORROWED
            | {
                CURVES: ("band", "middle", "yearAxis"),
                LAWS: ("flat", "yearTicks", "ranked"),
            },
        )
    )
