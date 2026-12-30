"""The figures of a page of chapter 9: one module for the page, and one HTML file a figure. The map and the small tools are those of chapter 7."""

from climates import HERE
from figures import BORROWED, BROWSER, REPORTS
from laws import CONFIG as LAWS

from geobench.tutorials.pages import write_page


def draw(name, page, bench, figures, data):
    """`write_page` with the tools of chapters 7 and 9."""
    if LAWS["inside"] != 0.9:
        raise ValueError("the figures, and the pages, are written for a 90 % range")
    drawing = [
        REPORTS / "xev-iberia-drivers/drivers.js",
        HERE / "climates.js",
        HERE / f"{name}.js",
    ]
    print(
        write_page(
            HERE,
            name,
            page,
            BROWSER / bench,
            figures,
            data,
            drawing=drawing,
            borrowed=BORROWED,
        )
    )
