"""The figures of tutorial 6.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-seville-fits/dvc.yaml:draw_l_moments
"""

import json

from laws import CONFIG as SHARED
from pages import draw
from shared import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "weights": "What an L-moment adds up",
    "drag": "Move the hottest year",
    "diagram": "Which law, from two ratios",
    "short": "Three fits on short records",
}
CONFIG = read_settings(__file__)
DIGITS = dict(sd=3, skew=3, l2=3, t3=4, shape=3, likely_shape=3)


def short(rows, digits):
    return [rounded(r, digits) for r in rows]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/l_moments.json").read_text())
    asked = read_settings(HERE / "fit_l_moments.py")
    d = fit["diagram"]
    draw(
        "l_moments",
        "xev_l_moments.md",
        "seville-l-moments",
        FIGURES,
        dict(
            first=fit["first"],
            maxima=rounded(fit["maxima"], 1),
            period=SHARED["period"],
            moments=rounded(fit["moments"], 4),
            drag={k: rounded(v, DIGITS.get(k, 2)) for k, v in fit["drag"].items()},
            diagram=dict(
                CONFIG["frame"],
                shapes=rounded(d["shapes"], 3),
                line=short(d["line"], 4),
                seville=rounded(d["seville"], 3),
                valencia=rounded(d["valencia"], 3),
                iberia=short(d["iberia"], 3),
                cloud={k: short(v, 3) for k, v in d["cloud"].items()},
            ),
            judge={
                name: dict(
                    level=round(j["level"], 2),
                    shape=asked["laws"][name],
                    rows=[
                        dict(
                            years=r["years"],
                            **{
                                way: rounded(
                                    [
                                        min(r[way][q] or 999, 999)
                                        for q in ("typical", "worst")
                                    ],
                                    3,
                                )
                                for way in ("l_moments", "likelihood", "posterior")
                            },
                        )
                        for r in j["rows"]
                    ],
                )
                for name, j in fit["judge"].items()
            },
        ),
    )
