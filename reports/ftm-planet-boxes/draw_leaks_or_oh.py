"""The figures of tutorial 31.4, from the saved numbers. Nothing is computed here."""

from geobench.tutorials.digits import thin

from drawing import draw, fit


FIGURES = {
    "twins": "Two worlds, one curve",
    "told": "The record, told three ways",
    "cloud": "The ridge",
    "fading": "The gas that watched OH",
    "score": "Which story fits better",
}


if __name__ == "__main__":
    f = fit("stories")
    draw("leaks_or_oh", "methane-leaks-or-oh", FIGURES, thin(f, 7))
