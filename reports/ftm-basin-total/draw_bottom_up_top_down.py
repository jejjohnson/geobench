"""The figures of tutorial 29.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_compare import NINETY
from fit_wide import CONFIG as WIDE

from geobench.tutorials.digits import thin


FIGURES = {
    "totals": "Every total we have",
    "steps": "From the list to the sky",
    "whatif": "Which error bar is wrong?",
    "loss": "How much of the gas is lost?",
    "together": "One number from several",
}


if __name__ == "__main__":
    f, account = fit("compare"), fit("account")
    draw(
        "bottom_up_top_down",
        "methane-bottom-up-top-down",
        FIGURES,
        thin(
            f
            | dict(
                lines=account["lines"],
                plain=account["plain"],
                ninety=NINETY,
                weeks_of_year=WIDE["weeks"],
            )
        ),
    )
