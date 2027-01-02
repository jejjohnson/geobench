"""The figures of tutorial 30.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from field import SIZE

from geobench.tutorials.digits import thin


FIGURES = {
    "share": "Share one pixel by hand",
    "down": "The box, brought down",
    "rule": "Which map to share by?",
    "rests": "Less than nothing",
    "ways": "Six ways to share",
}


if __name__ == "__main__":
    draw(
        "going_down",
        "methane-going-down",
        FIGURES,
        thin(fit("down")) | dict(box=SIZE.tolist()),
    )
