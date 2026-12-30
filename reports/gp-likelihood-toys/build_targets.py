"""One table of five targets at 149 Spanish weather stations, one per GP likelihood.

Run from the root of a geobench checkout, after downloading the record:

    python scripts/fetch_record.py spanish_network
    PYTHONPATH=src python build_targets.py targets.csv

Needs numpy, pandas, pyyaml and jaxtyping. Every rule that picks a day or a year is
written below, so that nothing was picked by looking at a map. Some dates of the record
have day and month swapped; the reader puts them right. Only the Student-t target keeps
the dates as published, since its faulty reading is one of them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geobench.worlds.observers.station import (
    read_locations,
    read_network,
    rows_with_true_dates,
)


RAW = Path("data/raw/spanish_network")
SCENARIO = yaml.safe_load(
    Path("configs/scenarios/spain_mean_high_map_v1.yaml").read_text()
)

YEAR = 2017  # the last year with a full summer at nearly every station
WET_MM = 1.0  # a wet day, the usual climate-index threshold
HOT_C = 35.0  # a hot day
HEAVY_MM = 20.0  # a day of heavy rain, another usual climate-index threshold
FAULTY_DAY = "2016-03-08"  # as published; the day with the largest fault: 26 °C too warm at one station


def main(out: str) -> None:
    network = read_network(
        RAW / "stations.csv", RAW / "ghcnd-stations.txt", **SCENARIO["network"]
    )
    names = list(network.names)
    places = read_locations(RAW / "ghcnd-stations.txt")
    wrong = SCENARIO["network"]["west_not_east"]
    longitude = [-places[n][1] if n in wrong else places[n][1] for n in names]

    columns = [
        "station",
        "date",
        "element",
        "value",
        "measure",
        "flag",
        "source",
        "time",
    ]

    def tidy(table: pd.DataFrame) -> pd.DataFrame:
        table["flag"] = table["flag"].replace("", None)
        table["date"] = pd.to_datetime(table["date"])
        table["value"] = table["value"].astype(float) / 10.0  # tenths of °C and of mm
        return table

    rows = tidy(
        pd.DataFrame(rows_with_true_dates(RAW / "stations.csv"), columns=columns)
    )
    published = tidy(
        pd.read_csv(RAW / "stations.csv", header=None, dtype=str, names=columns)
    )

    def wide(table: pd.DataFrame, element: str) -> pd.DataFrame:
        kept = table[table["element"] == element]
        return kept.pivot(index="date", columns="station", values="value")[names]

    good = rows[rows["flag"].isna()]
    highs, rain = wide(good, "TMAX"), wide(good, "PRCP")

    # Bernoulli: the day of the year closest to half wet, among days with 140 gauges
    year = rain[(rain.index.year == YEAR) & (rain.notna().sum(axis=1) >= 140)]
    share = (year >= WET_MM).where(year.notna()).mean(axis=1)
    day = (share - 0.5).abs().idxmin()
    wet = (rain.loc[day] >= WET_MM).astype(float).where(rain.loc[day].notna())

    # Poisson and Gumbel: stations that read 95 % of the days of May to September
    in_summer = (highs.index.year == YEAR) & highs.index.month.isin(range(5, 10))
    summer = highs[in_summer]
    enough = summer.notna().mean() >= 0.95
    hot_days = (summer > HOT_C).sum().where(enough)
    hottest = highs[highs.index.year == YEAR].max().where(enough)

    # Poisson again: days of heavy rain, at gauges that read 95 % of the year
    year = rain[rain.index.year == YEAR]
    heavy_days = (year >= HEAVY_MM).sum().where(year.notna().mean() >= 0.95)

    # Student-t: one day's highs with the readings that failed a check left in
    # and the dates as published: the fault is the reading of 3 August 2016
    faulty = published[
        (published["date"] == FAULTY_DAY) & (published["element"] == "TMAX")
    ]
    faulty = faulty.set_index("station").reindex(names)

    table = pd.DataFrame(
        {
            "station": names,
            "latitude": [places[n][0] for n in names],
            "longitude": longitude,
            "longitude_as_listed": [places[n][1] for n in names],
            "east_km": network.positions[:, 0],
            "north_km": network.positions[:, 1],
            "height_m": network.heights,
            "mean_high_c": network.highest,
            "wet_day": wet.to_numpy(),
            "heavy_rain_days": heavy_days.to_numpy(),
            "hot_days": hot_days.to_numpy(),
            "hottest_c": hottest.to_numpy(),
            "one_day_high_c": faulty["value"].to_numpy(),
            "one_day_flag": faulty["flag"].fillna("").to_numpy(),
        }
    )
    table.to_csv(out, index=False, float_format="%.4f")
    print(f"wet day: {day.date()}, {int(wet.sum())} wet of {int(wet.notna().sum())}")
    print(table.describe().T[["count", "mean", "std", "min", "max"]].round(2))


if __name__ == "__main__":
    main(sys.argv[1])
