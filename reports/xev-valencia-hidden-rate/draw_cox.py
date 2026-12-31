"""The figures of tutorial 17.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:draw_cox
"""

import json

from hidden import FITS, HERE
from pages import draw, weeks
from rain import daily_rain

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "toy": "A hidden rate and its events",
    "spread": "Counts that vary too much",
    "again": "After a wet day",
    "hidden": "The rate behind the rain",
}


if __name__ == "__main__":
    fit = json.loads((FITS / "cox.json").read_text())
    daily = {k: fit["daily"][k] for k in ("middle", "low", "high")}
    draw(
        "cox",
        "xev_cox_process.md",
        "valencia-hidden-rate",
        FIGURES,
        dict(
            toy=CONFIG["toy"],
            windows=fit["windows"],
            lags=list(range(1, read_settings(HERE / "fit_cox.py")["lags"] + 1)),
            looks={
                name: {k: rounded(look[k], 3) for k in ("spread", "again")}
                for name, look in fit["looks"].items()
            },
            weeks=weeks(
                CONFIG["weeks"], daily_rain(), dict(daily, season=fit["season"])
            ),
        ),
    )
