"""The figures of tutorial 26.3, from the saved numbers. Nothing is computed here."""

from counts import CONFIG as COUNTS
from figuring import draw, fit, thin
from fit_rate import CONFIG as FIT


FIGURES = {
    "limit": "Many short looks",
    "starts": "How many leaks were there?",
    "gaps": "New leaks a day, by who is counting",
    "covered": "What thirteen looks really watch",
    "trial": "When leaks last longer than the gap",
}


if __name__ == "__main__":
    f = fit("rate")
    draw(
        "share_to_rate",
        "methane-share-to-rate",
        FIGURES,
        dict(thin(f, 4), used_spell=FIT["spell"], level=COUNTS["level"]),
    )
