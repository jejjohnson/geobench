"""The figures of tutorial 34.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_cue import CONFIG as CUE

from geobench.tutorials.digits import thin


FIGURES = {
    "odds": "Does a hint from the wide eye help?",
    "hunt": "A hunt with few looks",
    "census": "The same looks as a count",
}


if __name__ == "__main__":
    f = fit("cue")
    numbers = {k: f[k] for k in ("odds", "hunt", "census")}
    draw(
        "tip_and_cue",
        "methane-tip-and-cue",
        FIGURES,
        thin(numbers | dict(round=CUE["round"], budgets=CUE["budgets"])),
    )
