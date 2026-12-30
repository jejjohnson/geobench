"""The figures of tutorial 16.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-central-italy/dvc.yaml:draw_hawkes
"""

import json

import numpy as np
import pandas as pd
from figures import draw, packed
from quakes import DAYS, HERE, START, make, quakes

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "year": "A year of quakes, one step for each",
    "jumps": "Every quake lifts the rate for a while",
    "rate": "The rate of quakes, before each one",
    "family": "Who set off whom: one guess",
    "hours": "What each model said, and what came",
}


def window(name, start, end):
    """A stretch of the record, in days since its start."""
    return dict(
        name=name,
        ends=[
            (pd.Timestamp(when) - START).total_seconds() / 86400
            for when in (start, end)
        ],
    )


def groups(rows):
    return [
        dict(hours=r["hours"], said=round(r["said"], 3), came=round(r["came"], 3))
        for r in rows
    ]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/hawkes.json").read_text())
    rng, models = np.random.default_rng(CONFIG["seed"]), fit["models"]
    draw(
        "hawkes",
        "xev_hawkes.md",
        "central-italy-hawkes",
        FIGURES,
        dict(
            times=packed(quakes()),
            made={
                name: packed(make(name, models[name]["whole"], 0.0, DAYS, 1, rng)[1])
                for name in ("constant", "exponential")
            },
            whole={
                name: rounded(models[name]["whole"], 4)
                for name in ("constant", "exponential")
            },
            toy=CONFIG["toy"],
            windows={
                figure: [window(*row) for row in rows]
                for figure, rows in CONFIG["windows"].items()
            },
            hours={name: groups(m["hours"]) for name, m in models.items()},
        ),
    )
