"""The figures of tutorial 9.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-two-climates/dvc.yaml:draw_probability_ratio
"""

import json

import numpy as np
from climates import CONFIG, HERE
from figures import grid_of_cells
from maps import YEARS, cell_of, heat
from pages import draw

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_probability_ratio.py")
FIGURES = {
    "event": "The hottest day of Madrid's record",
    "worlds": "The same day in two climates",
    "height": "The hotter the event, the larger the ratio",
    "draws": "Most draws have no ratio at all",
    "ahead": "Said in 2000, and what came",
    "map": "Once in 100 years today, and without the warming",
}


def short(curve):
    """Ratios with four digits."""
    return [[None if v is None else float(f"{v:.4g}") for v in r] for r in curve]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/probability_ratio.json").read_text())
    kept = np.load(HERE / "fits/probability_ratio.npz")
    days, when = heat()
    inside = (when.year >= YEARS[0]) & (when.year <= YEARS[-1])
    never, most = CONFIG["never"], -np.log10(CONFIG["never"])
    draw(
        "probability_ratio",
        "xev_probability_ratio.md",
        "iberia-more-likely-heat",
        FIGURES,
        dict(
            never=never,
            years=[int(YEARS[0]), int(YEARS[-1])],
            place=ASKED["place"],
            split=ASKED["split"],
            event={k: fit[k] for k in ("year", "height", "warming")},
            highs=pack(days[inside, cell_of(ASKED["place"])], scale=10),
            x=rounded(fit["x"], 3),
            kept=rounded(fit["kept"], 3),
            heights=rounded(np.linspace(*ASKED["heights"][:2], ASKED["heights"][2]), 2),
            curves={k: short(fit[k]["curve"]) for k in ("page", "both")},
            bins=fit["bins"],
            endless=fit["endless"],
            draws=ASKED["draws"],
            test={
                k: rounded(fit["test"][k], 3) for k in ("by_year", "foreseen_by_year")
            },
            map=dict(
                grid_of_cells(),
                low=pack(np.clip(np.log10(kept["ratio"][:, 1]), -1, most), scale=1000),
                level=pack(kept["level"], scale=10),
                before=pack(np.log10(np.maximum(kept["before"], never)), scale=1000),
            ),
        ),
    )
