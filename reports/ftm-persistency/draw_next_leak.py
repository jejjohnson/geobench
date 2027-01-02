"""The figures of tutorial 26.4, from the saved numbers. Nothing is computed here."""

from counts import CONFIG as COUNTS
from figuring import draw, fit, thin
from fit_wait import CONFIG as FIT


FIGURES = {
    "nothing": "Nothing yet",
    "shift": "Is it worth the drive?",
    "after": "It has been quiet for a while",
    "basin": "The chance fades with every empty day",
    "well": "How long is too quiet?",
}


if __name__ == "__main__":
    f = fit("wait")
    draw(
        "next_leak",
        "methane-next-leak",
        FIGURES,
        dict(thin(f, 4), level=COUNTS["level"], fewest=FIT["fewest"]),
    )
