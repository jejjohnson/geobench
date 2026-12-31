"""The figures of tutorial 9.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-two-climates/dvc.yaml:draw_intensity
"""

import json

import numpy as np
import pandas as pd
from climates import CONFIG, HERE
from figures import grid_of_cells
from maps import YEARS
from pages import draw

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_intensity.py")
FIGURES = {
    "gap": "One event, two gaps between the climates",
    "rarity": "How much hotter, for common and for rare days",
    "ahead": "The change foreseen in 2000, and the one that came",
    "network": "The same places, seen by stations and by the maps",
    "map": "How much hotter and wetter, in the maps and at the stations",
}


def smoothed(values):
    """A running mean over so many years, None where the window leaves the record."""
    wide = pd.Series(values).rolling(ASKED["smooth"], center=True).mean()
    return rounded(wide, 3)


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/intensity.json").read_text())
    cube = np.load(HERE / "fits/intensity.npz")
    madrid = fit["madrid"]
    draw(
        "intensity",
        "xev_intensity.md",
        "iberia-hotter-and-wetter",
        FIGURES,
        dict(
            never=CONFIG["never"],
            years=[int(YEARS[0]), int(YEARS[-1])],
            event={k: madrid[k] for k in ("year", "height", "warming")},
            laws={
                k: dict(
                    middle=rounded([n[0] for n in madrid[k]["numbers"]], 4),
                    curve=rounded(madrid[k]["curve"], 3),
                )
                for k in ("page", "both")
            },
            often=rounded(np.geomspace(*ASKED["curve"][:2], ASKED["curve"][2]), 3),
            test={
                k: rounded(cube[f"{k}_stations_early"][:, :2], 2)
                for k in ("heat", "rain")
            },
            names={k: fit[k]["names"] for k in ("heat", "rain")},
            network={
                k: {
                    who: dict(
                        years=rounded(fit[k][who]["together"]["by_year"], 2),
                        smooth=smoothed(fit[k][who]["together"]["by_year"]),
                    )
                    for who in ("stations", "same")
                }
                for k in ("heat", "rain")
            },
            map=dict(
                grid_of_cells(),
                heat=pack(cube["heat_cells"], scale=100),
                rain=pack(cube["rain_cells"], scale=10),
                stations={
                    k: dict(
                        cell=fit[k]["pairs"]["cell"],
                        change=rounded(cube[f"{k}_stations"], 1),
                    )
                    for k in ("heat", "rain")
                },
            ),
        ),
    )
