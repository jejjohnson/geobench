"""The figures of tutorial 31.2, from the saved numbers. Nothing is computed here."""

from geobench.tutorials.digits import thin

from drawing import draw, fit


FIGURES = {
    "halves": "The north and the south",
    "clock": "A gas that only people make",
    "puff": "A puff in the north",
    "taps": "A tap for each half",
    "guess": "Your own planet",
    "parity": "Which half cleans better",
}


if __name__ == "__main__":
    f = fit("two_boxes")
    draw("two_boxes", "methane-two-boxes", FIGURES, thin(f, 5))
