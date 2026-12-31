"""The figures of tutorial 24.7, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:draw_season
"""

import json

import numpy as np
from by_day import HERE, Days
from drawn import REPORTS, country, show
from fit_season import CONFIG as FIT

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "seasons": "Fifteen fire seasons",
    "ahead": "The fires that are still to come",
    "morning": "Ten teams on one morning",
    "calls": "The days on which teams are called",
    "held": "How many can be out at once",
    "window": "Hectares inside and outside the season",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/season.json").read_text())
    days, year = Days(), FIT["shown"]["year"]
    with np.load(HERE / "fits/season.npz") as f:
        worth, usual, burned, daily, called = (f[k] for k in ("worth", "usual", "burned", "out1", "out3"))
    # what a box is worth on a day, on a log axis that all days share: 1 is the highest of the season, 0 the share `faint` of it
    low = worth.max() * CONFIG["faint"]
    shade = np.log(np.maximum(worth, low) / low) / np.log(worth.max() / low)
    pairs = lambda out: [np.flatnonzero(v).tolist() for v in out.T]
    show(
        "fire_season",
        "portugal-fire-season",
        FIGURES,
        dict(
            country=country(days),
            season={k: fit[k] for k in ("years", "months", "came", "calendar", "weather", "area", "october", "outside")},
            moments=[{k: r[k] for k in ("year", "start", "came")} | {w: r[w]["range"] for w in ("calendar", "level", "season", "weather")} for r in fit["moments"]],
            teams=[[w["way"], w["teams"], w["at_once"], *rounded([*w["area"], w["used"]], 4), w["out"]] for w in fit["teams"]],
            shown=dict(
                year=year,
                worth=pack(np.round(255 * shade.T), "u1"),
                ends=rounded([low, worth.max()], 2),
                usual=np.flatnonzero(usual).tolist(),
                daily=pairs(daily),
                called=pairs(called),
                burned=[[int(b), int(t), round(float(burned[b, t]))] for b, t in zip(*np.nonzero(burned >= 1), strict=True)],
            ),
            whole=CONFIG["whole"],
        ),
        more={REPORTS / "xev-seville-hottest-day/seville.js": ("arrows",), REPORTS / "xev-seven-cases/panels.js": ("bar",)},
    )
