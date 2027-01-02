"""The figures of tutorial 30.7, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "kinds": "What one site gives off",
    "against": "Told from the others",
    "rule": "Which count carries best?",
    "world": "The world",
    "top": "The largest that are missing",
}


if __name__ == "__main__":
    draw(
        "to_the_world",
        "methane-to-the-world",
        FIGURES,
        thin(fit("world")),
    )
