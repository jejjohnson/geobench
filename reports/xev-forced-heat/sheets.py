"""The figures of a page of chapter 11: one module for the page, and one HTML file a figure. The map and the small tools are those of chapters 7 and 9."""

from figures import BORROWED, BROWSER, REPORTS
from laws import CONFIG as LAWS
from maps import YEARS, cell_of, heat
from weigh import HERE

from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page


TOOLS = {
    **BORROWED,
    REPORTS / "gp-four-forms/start.js": ("normals",),
    REPORTS / "xev-moving-heat/moving.js": ("beyond", "yearAxis", "band", "middle"),
}


def highs(place):
    """The highest temperature of every day of the record, as the standard plot of yearly maxima wants it."""
    days, when = heat()
    inside = (when.year >= YEARS[0]) & (when.year <= YEARS[-1])
    return pack(days[inside, cell_of(place)], scale=10)


def draw(name, page, bench, figures, data):
    """`write_page` with the tools of chapters 7 and 9."""
    if LAWS["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    drawing = [
        REPORTS / "xev-iberia-drivers/drivers.js",
        REPORTS / "xev-two-climates/climates.js",
        HERE / "forced.js",
        HERE / f"{name}.js",
    ]
    sizes = write_page(
        HERE,
        name,
        page,
        BROWSER / bench,
        figures,
        data,
        drawing=drawing,
        borrowed=TOOLS,
    )
    print(sizes)
