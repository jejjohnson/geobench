"""The figures of tutorial 23.1, from the saved numbers. Nothing is computed here.

pixi run dvc repro reports/xev-iberia-cube/dvc.yaml:draw_cube_maxima
"""

import json

import numpy as np
from boards import draw, land
from cube import FIRST, HERE
from fit_extract import CONFIG as FIT

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "record": "Every day of a cell, and the maximum of each year",
    "pieces": "How the pieces of a cube lie",
    "clock": "When does a day start?",
    "tops": "A maximum for each cell and year",
    "lines": "Three thresholds for a map",
    "order": "First the mean, or first the maximum?",
}


def day_numbers(days):
    """Days since 1950 began."""
    return (days - np.datetime64(f"{FIRST}-01-01")).astype(int)


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/extract.json").read_text())
    with np.load(HERE / "fits/extract.npz") as f:
        kept = dict(f)
    many = len(FIT["places"])
    draw(
        "cube_maxima",
        "iberia-cube-maxima",
        FIGURES,
        dict(
            map=land(),
            first=FIRST,
            names=list(FIT["places"]),
            lines=[p["line"] for p in fit["places"].values()],
            rain=[pack(kept[f"rain_at_{i}"], "u2", scale=10) for i in range(many)],
            heat=[pack(kept[f"heat_at_{i}"], scale=10) for i in range(many)],
            peaks=[pack(kept[f"peak_at_{i}"], "u2") for i in range(many)],
            pieces=CONFIG["pieces"],
            storm=json.loads((HERE / "data/storm.json").read_text()),
            more=dict(rain=pack(kept["more_rain"], scale=1000), morning=pack(kept["more_morning"], scale=1000)),
            tops=dict(rain=pack(kept["rain"], "u2", scale=10), heat=pack(kept["heat"], scale=10)),
            when=pack(day_numbers(kept["rain_day"]), "u2"),
            season=pack(kept["season"].argmax(1), "u1"),
            blocks=[dict(side=b["side"], ratio=rounded(b["ratio"], 4)) for b in fit["blocks"]],
            height=FIT["height"],
            days={k: pack(kept[f"days_{k}"], scale=100) for k in ("height", "all", "wet")} | dict(events=pack(kept["events"], scale=100)),
            line={k: pack(kept[f"line_{k}"], scale=10) for k in ("all", "wet")},
        ),
    )
