"""The figures of tutorial 8.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-moving-heat/dvc.yaml:draw_splines
"""

import json

from curves import Bumps
from moving import HERE
from pages import draw, record
from trends import record as years_of

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "bumps": "A curve made of bumps",
    "rough": "How rough may the curve be?",
    "future": "What comes after the last year",
    "judge": "Records whose location moves in a known way",
}


def thin(row):
    """The two lines of a curve, short enough for a page."""
    return {k: rounded(row[k], 2) for k in ("location", "level")}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/splines.json").read_text())
    line = json.loads((HERE / "fits/linear_trend.json").read_text())
    asked = read_settings(HERE / "fit_splines.py")
    years = years_of()[0]
    straight = dict(
        location=line["moves"]["location"], level=line["moves"]["periods"]["100"]
    )
    draw(
        "splines",
        "xev_splines.md",
        "seville-smooth-trend",
        FIGURES,
        dict(
            {k: v for k, v in record().items() if k in ("first", "maxima", "period")},
            basis=dict(
                years=fit["basis"]["years"],
                bumps=rounded(fit["basis"]["bumps"], 4),
                centres=Bumps(years[0], years[-1], fit["spacing"]).centres.tolist(),
            ),
            weights=rounded(fit["weights"], 3),
            dial=[
                dict(
                    tau=r["tau"],
                    free=round(r["free"], 2),
                    location=rounded(r["location"], 2),
                    last=rounded(r["level"][-1], 2),
                )
                for r in fit["dial"]
            ],
            years=[int(v) for v in fit["curves"]["2"]["years"]],
            curves=dict(
                {k: thin(v) for k, v in fit["curves"].items()}, line=thin(straight)
            ),
            later=line["later"],
            records=asked["judge"]["records"],
            judge={
                way: dict(
                    {
                        k: dict(off=round(v["off"], 3), one=rounded(v["one"], 2))
                        for k, v in row.items()
                        if k not in ("true", "seen")
                    },
                    true=rounded(row["true"], 2),
                    seen=rounded(row["seen"], 1),
                )
                for way, row in fit["judge"].items()
            },
        ),
    )
