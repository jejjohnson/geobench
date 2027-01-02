"""The figures of tutorial 30.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "field": "One field, three eyes",
    "real": "The same box, four times",
    "sizes": "Who holds the gas?",
    "blocks": "How good, and for how large a square?",
}


if __name__ == "__main__":
    draw(
        "three_eyes",
        "methane-three-eyes",
        FIGURES,
        thin(fit("views")),
    )
