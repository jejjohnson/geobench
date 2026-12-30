"""The figures of tutorial 9.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-two-climates/dvc.yaml:draw_records
"""

import json

import numpy as np
from climates import HERE
from figures import grid_of_cells
from fit_records import CONFIG, FIRST, LAST, seville
from pages import draw

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.years import day_after_day


FIGURES = {
    "years": "Four records in 75 years",
    "counting": "How many records a climate brings",
    "dates": "Every record of every date",
    "pieces": "Hot and cold records, against a climate that stands still",
    "drift": "The chance of a record, with and without a drift",
    "map": "When each place had its hottest day",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/records.json").read_text())
    years, dates = fit["years"], fit["calendar"]
    n = CONFIG["made"]
    draw(
        "records",
        "xev_records.md",
        "seville-records",
        FIGURES,
        dict(
            years=[FIRST, LAST],
            highs=pack(day_after_day(seville(), FIRST), scale=10, missing=-999),
            fell=years["fell"],
            many=years["many"],
            still=rounded(years["still"], 5),
            moving=rounded(np.array(years["moving"]) / n, 5),
            dates={
                k: dict(
                    year=pack(np.array(dates[k]["when"])[:, 0], "u1"),
                    date=pack(np.array(dates[k]["when"])[:, 1], "i2"),
                )
                for k in ("hot", "cold")
            },
            pieces=dict(
                years=CONFIG["pieces"],
                due=rounded(dates["should"], 1),
                **{
                    k: dict(
                        came=dates[k]["pieces"],
                        still=rounded(dates[k]["still"], 0),
                    )
                    for k in ("hot", "cold")
                },
            ),
            drift=dict(seville=years["drift"], globe=fit["globe"]["drift"]),
            map=dict(
                grid_of_cells(),
                year=pack(fit["cells"]["year"], "u1", zero=1900),
                many=pack(fit["cells"]["many"], "u1"),
            ),
        ),
    )
