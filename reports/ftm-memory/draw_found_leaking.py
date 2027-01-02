"""The figures of tutorial 27.7, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "game": "Ten looks at every site",
    "mixed": "Who gets onto the list",
    "gas": "The days after the find",
    "permian": "What the list promised",
}


if __name__ == "__main__":
    draw("found_leaking", "methane-found-leaking", FIGURES, thin(fit("found"), 4))
