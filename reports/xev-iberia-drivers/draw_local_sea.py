"""The figures of tutorial 7.6, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml:draw_local_sea
"""

import json

import pandas as pd
from figures import draw
from laws import HERE

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_local_sea.py")
FIGURES = {
    "record": "The autumns of Valencia, and the sea before",
    "calendar": "The sea before the storm, and after it",
    "city": "Valencia's rain against the sea of the month before",
    "power": "What one gauge could see",
    "coast": "Every gauge by itself, and all of them together",
    "checks": "The same question in other ways",
    "levels": "The 100-year day of Valencia's autumn",
}
CHECKS = {  # which effect of which fit, and its words
    "sea": ("sea", "the sea of the month before"),
    "both": ("sea", "…next to the globe"),
    "lows": ("sea", "…and the days with a low"),
    "first": ("sea", f"only until {ASKED['halves'] - 1}"),
    "second": ("sea", f"only since {ASKED['halves']}"),
    "month9": ("sea", "September only"),
    "month10": ("sea", "October only"),
    "month11": ("sea", "November only"),
    "others": ("sea", "without the gauge of Valencia"),
    "same": ("same", "the sea of the same month"),
    "months": ("same", "…next to the month before"),
}


def days():
    """The rain of every autumn day in Valencia, tenths of a mm, a row for each year; -1 for a day without a reading."""
    rain = pd.read_csv(
        HERE.parent / "xev-valencia-wettest-day/data/noaa.csv", parse_dates=["day"]
    ).set_index("day")
    first, last = ASKED["years"]
    months = ASKED["autumn"]
    rows = [
        rain.rain.reindex(
            pd.date_range(f"{y}-{months[0]:02d}-01", f"{y}-{months[-1]:02d}-30")
        )
        for y in range(first, last + 1)
    ]
    return [(10 * r).fillna(-1).round().astype(int).tolist() for r in rows]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/local_sea.json").read_text())
    power = json.loads((HERE / "fits/local_power.json").read_text())
    storm, city, coast = fit["storm"], fit["city"], fit["coast"]
    draw(
        "local_sea",
        "xev_local_sea.md",
        "valencia-local-sea",
        FIGURES,
        dict(
            years=fit["years"],
            low=ASKED["low"],
            physics=100 * ASKED["physics"],
            days=pack(days(), "i2"),
            storm=dict(
                {k: storm[k] for k in ("year", "date", "steps")},
                before=ASKED["daily"]["before"],
                calendar=rounded(storm["calendar"], 2),
                **{
                    k: rounded(storm[k], 2)
                    for k in ("rain", "raw", "odd", "course", "error")
                },
            ),
            city=dict(
                {k: city[k] for k in ("year", "month")},
                top=rounded(city["top"], 1),
                sea=rounded(city["sea"], 2),
                means=rounded(city["means"], 2),
                axis=rounded(city["axis"], 2),
                levels={k: rounded(v, 1) for k, v in city["levels"].items()},
                law=rounded(city["alone"], 4),
                shared=rounded(city["shared"], 4),
            ),
            effect=dict(
                alone=rounded(fit["one"]["sea"]["effects"]["sea"], 1),
                coast=rounded(coast["sea"]["effects"]["sea"], 1),
            ),
            lines={k: rounded(v, 3) for k, v in fit["lines"].items()},
            gauges=[
                dict(g, at=rounded(g["at"], 2), effect=rounded(g["effect"], 1))
                for g in fit["gauges"]
            ],
            made=dict(
                years=ASKED["made"]["years"],
                effects=ASKED["made"]["effects"],
                rows=power,
            ),
            checks=[
                [words, rounded(coast[k]["effects"][c], 1), c]
                for k, (c, words) in CHECKS.items()
            ],
        ),
    )
