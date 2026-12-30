"""The figures of tutorial 17.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:draw_regimes
"""

import json

from hidden import FITS
from pages import draw, weeks
from rain import daily_rain

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "toy": "Off, on, and its events",
    "states": "When it was on",
    "dry": "Rain after dry days",
}


if __name__ == "__main__":
    fit = json.loads((FITS / "regimes.json").read_text())
    curve = json.loads((FITS / "cox.json").read_text())["daily"]["middle"]
    draw(
        "regimes",
        "xev_regimes.md",
        "valencia-off-or-on",
        FIGURES,
        dict(
            toy=CONFIG["toy"],
            weeks=weeks(CONFIG["weeks"], daily_rain(), dict(on=fit["on"], gp=curve)),
            dry=fit["dry"],
            groups=[{k: round(v, 4) for k, v in one.items()} for one in fit["groups"]],
        ),
    )
