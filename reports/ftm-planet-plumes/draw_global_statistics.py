"""The figures of tutorial 34.5, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_total import CONFIG as TOTAL

from geobench.tutorials.digits import thin


FIGURES = {
    "sizes": "Every instrument sees its own leaks",
    "tail": "Is it a power law?",
    "budget": "Giants, small leaks, and no leak at all",
}


if __name__ == "__main__":
    f = fit("total")
    draw(
        "global_statistics",
        "methane-global-statistics",
        FIGURES,
        thin(
            dict(
                sizes=f["sizes"],
                year=f["year"],
                shares=f["shares"],
                known=TOTAL["known"],
            )
        ),
    )
