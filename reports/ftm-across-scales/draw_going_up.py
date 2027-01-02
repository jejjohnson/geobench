"""The figures of tutorial 30.2, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "rules": "Gas on a tilted grid",
    "dilute": "One leak in a pixel",
    "misses": "Count what was missed",
    "real": "The plane beside two satellites",
}


if __name__ == "__main__":
    draw(
        "going_up",
        "methane-going-up",
        FIGURES,
        {k: v for k, v in thin(fit("up"), 6).items() if k != "show"},
    )
