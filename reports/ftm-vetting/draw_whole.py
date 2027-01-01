"""The figures of tutorial 18.10, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "scene": "Every candidate of the desert, and its tests",
    "counts": "What each test keeps",
    "same": "One call against our own steps",
}


if __name__ == "__main__":
    f = fit("whole")
    draw(
        "whole",
        FIGURES,
        dict(
            map=packed(f["map"], 50),
            thin=f["thin"],
            rows=thin(f["rows"], 4),
            counts=f["counts"],
            operator=thin(f["operator"], 4),
        ),
    )
