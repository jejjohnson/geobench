"""The figures of tutorial 28.2, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "spread": "How unequal is a log-normal?",
    "laws": "Four laws, one pile of readings",
    "below": "Where the gas is",
    "ratio": "The plane over the laser",
    "top": "Who makes the gas",
}


if __name__ == "__main__":
    draw("few_leaks", "methane-few-leaks", FIGURES, thin(fit("few"), 4))
