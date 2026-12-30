"""The figures of tutorial 7.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml:draw_harmonics
"""

import json

import numpy as np
import pandas as pd
from figures import draw
from fit_harmonics import CONFIG as ASKED, days
from laws import HERE

from geobench.tutorials.figures import pack, rounded


FIGURES = {
    "record": "88 years of rain, folded on one",
    "waves": "A few waves, and their sum",
    "choice": "How many waves?",
    "levels": "The rare day of each month",
    "year": "Twelve months make a year",
    "who": "Which month brings the storm?",
}


def place_in_year(when):
    """Where a day is in the year, in thousandths of a month from the first of January."""
    return np.round(1000 * (when.month - 1 + (when.day - 0.5) / when.days_in_month))


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/harmonics.json").read_text())
    rain = days()
    wet = rain[rain >= ASKED["rainy"]]
    # the day of the wettest day of each month, the first one if there are more
    of = rain.groupby([rain.index.year, rain.index.month]).idxmax()
    top = pd.DatetimeIndex(
        of.loc[list(zip(fit["months"]["year"], fit["months"]["month"], strict=True))]
    )
    draw(
        "harmonics",
        "xev_harmonics.md",
        "valencia-monthly-waves",
        FIGURES,
        dict(
            years=fit["years"],
            period=ASKED["period"],
            waves=ASKED["waves"],
            most=ASKED["most_waves"],
            storm=ASKED["storm"],
            autumn=ASKED["autumn"],
            days=dict(
                at=pack(place_in_year(wet.index), "u2"), rain=pack(wet, scale=10)
            ),
            months=dict(fit["months"], at=place_in_year(top).astype(int).tolist()),
            mean=rounded(fit["mean"], 1),
            storms=fit["storms"],
            fits={
                k: dict(
                    unknowns=f["unknowns"],
                    hidden=round(f["hidden"], 1),
                    location=rounded(f["location"], 2),
                    month=rounded(f["month"], 1),
                )
                for k, f in fit["fits"].items()
            },
            alone=dict(
                unknowns=fit["alone"]["unknowns"],
                hidden=round(fit["alone"]["hidden"], 1),
                location=rounded(fit["alone"]["location"], 2),
                month=rounded(fit["alone"]["month"], 1),
            ),
            periods=rounded(fit["periods"], 3),
            curve=rounded(fit["curve"], 1),
            yearly=dict(
                maxima=fit["yearly"]["maxima"],
                curve=rounded(fit["yearly"]["curve"], 1),
            ),
            levels=fit["levels"],
            share=rounded(fit["share"], 4),
        ),
    )
