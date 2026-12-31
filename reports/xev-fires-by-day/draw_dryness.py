"""The figures of tutorial 22.5, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:draw_dryness
"""

import json

import numpy as np
from by_day import HERE, Days
from drawn import country, show
from fit_dryness import CONFIG as FIT

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "store": "A store of water that you can change",
    "two": "The two stores of the fit",
    "back": "After a day of rain",
    "sorted": "From wet ground to dry ground",
    "springs": "Five early springs",
    "ladder": "Is it better, and than what?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/dryness.json").read_text())
    days, saved = Days(), np.load(HERE / "fits/dryness.npz")
    sums = {"came": days.counts.sum(0)} | {k: np.exp(saved[k]).sum(0) for k in ("today", "two")}
    early = np.isin(days.dates.month, CONFIG["months"])
    springs = {
        int(year): {k: round(float(v[early & (days.dates.year == year)].sum())) for k, v in sums.items()}
        for year in np.unique(days.dates.year[~days.known])
    }
    one = {k: round(float(v[days.dates.get_loc(CONFIG["day"])])) for k, v in sums.items()}
    print(springs, one)
    show(
        "space_time_ode",
        "portugal-fires-dryness",
        FIGURES,
        dict(
            country=country(days),
            springs=springs,
            one=one,
            year=FIT["story"][0][:4],
            rain=f"{FIT['after']['rain']:g}",
            **{k: fit[k] for k in ("stores", "spots", "back", "groups", "scores", "more")},
        ),
    )
