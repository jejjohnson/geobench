"""The figures of tutorial 3.5, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_sources import CONFIG as SOURCES

from geobench.tutorials.digits import thin


FIGURES = {
    "sum": "Two leaks add up",
    "strip": "A line, and points on a line",
    "far": "When will a point do?",
    "real": "How wide real plumes start",
    "camera": "A field, for a camera",
    "ship": "A source that moves",
}


if __name__ == "__main__":
    f = fit("sources")
    draw(
        "many_sources",
        "methane-many-sources",
        FIGURES,
        thin(
            {
                **{k: f[k] for k in ("point", "points", "camera", "real")},
                "line": SOURCES["line"],
            }
        ),
    )
