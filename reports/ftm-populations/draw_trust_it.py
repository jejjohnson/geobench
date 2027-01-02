"""The figures of tutorial 28.5, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "asked": "Forty questions with a known answer",
    "ranks": "Where the truth falls",
    "holds": "Does the range keep its word?",
    "swap": "Three people with other beliefs",
    "hidden": "Each flight, from the others",
}


if __name__ == "__main__":
    data = dict(fit("trust"), flights=fit("flights"))
    draw("trust_it", "methane-trust-it", FIGURES, thin(data, 4))
