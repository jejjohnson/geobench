"""The figures of a page of chapter 8: one module for the page, and one HTML file a figure."""

from gas import HERE

from geobench.tutorials.pages import write_page


REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet", "rules"),
    REPORTS / "xev-seville-hottest-day/seville.js": ("upright", "arrows"),
}


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        data,
        drawing=[HERE / "light.js", HERE / f"{name}.js"],
        borrowed=BORROWED,
    )
