"""The figures of tutorial 28.3, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "camera": "A camera that gets worse",
    "wind": "One camera, more and more wind",
    "sides": "Back to the leaks",
    "repair": "How far back can we go?",
}


if __name__ == "__main__":
    data = dict(fit("missing"), repair=fit("repair")["laws"])
    draw("missing_mass", "methane-missing-mass", FIGURES, thin(data, 4))
