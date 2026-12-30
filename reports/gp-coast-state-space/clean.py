"""The daily anomalies in `fits/anomalies.csv` from the hourly readings: tides, air pressure, trend and season off.

pixi run python reports/gp-coast-state-space/clean.py
"""

import numpy as np
import pandas as pd

import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HOLE_H = CONFIG["hole_h"]  # the longest hole that a straight line may fill, hours
CM_PER_HPA = (
    100 * 100 / (1025 * 9.81)
)  # one hPa more air pushes the sea down by this much


def noon(hourly):
    """Three running means of 24, 24 and 25 hours take the tides out, and noon stands for the day."""
    for hours in (24, 24, 25):
        hourly = hourly.rolling(hours, center=True).mean()
    return hourly[hourly.index.hour == 12]


def usual(days):
    """The mean, a trend, a yearly and a half-yearly wave."""
    years = (days - pd.Timestamp("2012-01-01")).days.to_numpy() / 365.25
    pairs = [f(2 * np.pi * k * years) for k in (1, 2) for f in (np.cos, np.sin)]
    return np.stack([np.ones(len(years)), years, *pairs], axis=1)


def patch(level):
    """Straight lines over the short holes, and only over those."""
    empty = level.isna()
    length = empty.groupby((~empty).cumsum()).transform("sum")
    return level.interpolate(limit_area="inside").where(~empty | (length <= HOLE_H))


if __name__ == "__main__":
    with np.load(model.HERE / "data/sea.npz") as file:
        hours = pd.date_range(
            str(file["start"]), periods=len(file["level_mm"]), freq="h"
        )
        level = pd.DataFrame(
            np.where(
                file["level_mm"] == file["missing"], np.nan, file["level_mm"] / 10
            ),
            hours,
            list(model.GAUGES),
        )
        six = pd.date_range(
            str(file["start"]), periods=len(file["pressure_hpa"]), freq="6h"
        )
        air = (
            pd.DataFrame(file["pressure_hpa"], six, level.columns)
            .reindex(hours)
            .interpolate()
        )
    print("missing hours", int(level.isna().sum().sum()), "of", level.size)
    level = level.apply(patch)
    raw = noon(level)
    sea = raw + CM_PER_HPA * (noon(air) - 1013)
    table = {}
    for name, frame in (("raw", raw), ("sea", sea)):
        frame = frame.loc["2005-01-01":"2024-12-31"]
        frame.index = frame.index.normalize()
        early = frame.loc[: model.LAST_FIT_DAY]
        rest = {}
        for gauge in frame:
            there = early[gauge].notna().to_numpy()
            amounts = np.linalg.lstsq(
                usual(early.index)[there], early[gauge].to_numpy()[there], rcond=None
            )[0]
            rest[gauge] = frame[gauge] - usual(frame.index) @ amounts
        table[name] = pd.DataFrame(rest)
    (model.HERE / "fits").mkdir(exist_ok=True)
    table["sea"].rename_axis("date").round(3).to_csv(model.HERE / "fits/anomalies.csv")
    about = pd.DataFrame(
        dict(
            spread_cm=table["sea"].std(),
            spread_with_air_cm=table["raw"].std(),
            missing_days=table["sea"].isna().sum(),
        )
    )
    about.rename_axis("gauge").round(3).to_csv(model.HERE / "fits/gauges.csv")
    print(about.round(2), int(about["missing_days"].sum()), "of", table["sea"].size)
