"""Write the seven series of the report from the records geobench downloads.

    PYTHONPATH=<geobench>/src python build_series.py <geobench checkout>

Needs numpy, pandas, jaxtyping and statsmodels (which ships the CO2 series). First run, in
geobench: scripts/fetch_record.py florida_current, madrid_retiro and spanish_network.
Every file has a row for each step of its time axis; an empty y was not measured.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from geobench.worlds.observers.cable import read_dated_transport
from geobench.worlds.observers.station import read_station

RAW, OUT = (
    Path(sys.argv[1]) / "data" / "raw",
    Path(__file__).resolve().parent / "series",
)
OUT.mkdir(exist_ok=True)


def write(name, table):
    table.to_csv(OUT / f"{name}.csv", index=False)
    print(f"{name:15s} {len(table):6d} steps, {table['y'].notna().sum():6d} measured")


# 1. The Florida Current, one transport a day   [Sv]
dates, transport = read_dated_transport(sorted((RAW / "florida_current").iterdir()))
write(
    "transport",
    pd.DataFrame({"date": dates, "t": np.arange(len(dates)), "y": transport.round(1)}),
)

# 2-5. Madrid Retiro
station = read_station(RAW / "madrid_retiro" / "SP000003195.csv")
days = pd.date_range("1920-01-01", periods=len(station.years))
madrid = pd.DataFrame({"high": station.highest, "rain": station.rain}, index=days)
rain = madrid.loc["1991":"2020", "rain"]  # the WMO normal period
wet = (rain >= 1.0).astype(float).where(rain.notna())
write(
    "wet_day",
    pd.DataFrame({"date": rain.index, "t": np.arange(len(rain)), "y": wet.to_numpy()}),
)

by_year = madrid["high"].groupby(madrid.index.year)
summer = madrid.loc[madrid.index.month.isin(range(5, 10)), "high"]
read = summer.notna().groupby(summer.index.year).sum()  # of 153 days, May to September
hot = (summer >= 35.0).groupby(summer.index.year).sum().where(read >= 150)
write(
    "hot_days", pd.DataFrame({"date": hot.index, "t": hot.index, "y": hot.to_numpy()})
)
month = madrid.index.to_period("M")
heavy = (madrid["rain"] >= 10.0).groupby(month).sum()
whole = madrid["rain"].notna().groupby(month).mean() >= 0.95
write(
    "heavy_rain",
    pd.DataFrame(
        {
            "date": heavy.index.astype(str) + "-15",
            "t": 1920 + (np.arange(len(heavy)) + 0.5) / 12,
            "y": heavy.where(whole).to_numpy(),
        }
    ),
)
hottest = by_year.max().where(by_year.count() >= 350)
write(
    "hottest",
    pd.DataFrame({"date": hottest.index, "t": hottest.index, "y": hottest.to_numpy()}),
)

# 6. A mountain station minus its neighbours, with days whose date is wrong   [°C]
STATION = "SPE00156270"  # 2,247 m, Pyrenees
NEIGHBOURS = [
    "SPE00156558",
    "SPE00156027",
    "SPE00156018",
    "SPE00156198",
    "SPE00156099",
    "SPE00156495",
]
rows = pd.read_csv(
    RAW / "spanish_network" / "stations.csv",
    header=None,
    dtype=str,
    names=["station", "date", "element", "value", "m", "flag", "source", "time"],
)
rows = rows[(rows.element == "TMAX") & rows.station.isin([STATION, *NEIGHBOURS])]
rows = rows.assign(
    date=pd.to_datetime(rows.date, format="%Y%m%d"), value=rows.value.astype(float) / 10
)
rows = rows[rows.date < "2019"]  # from 2019 the neighbours have the wrong dates too
good = rows[rows.flag.isna()].pivot(index="date", columns="station", values="value")[
    NEIGHBOURS
]
around = good.mean(axis=1).where(good.notna().sum(axis=1) >= 4)
own = rows[rows.station == STATION].set_index("date").value
calendar = pd.date_range("2010-01-01", "2018-12-31")
difference = (own.reindex(calendar) - around.reindex(calendar)).round(2)
# January to June 2016: only days 7 to 12, and each is a copy of the day with month and day swapped
wrong = (calendar.year == 2016) & (calendar.month <= 6) & difference.notna().to_numpy()
true_date = [
    pd.Timestamp(d.year, d.day, d.month) if w else pd.NaT
    for d, w in zip(calendar, wrong)
]
for day, moved in zip(calendar, true_date):
    if moved is not pd.NaT:
        assert own[day] == own[moved], "a wrong day is not a copy of its true day"
write(
    "station_gap",
    pd.DataFrame(
        {
            "date": calendar,
            "t": np.arange(len(calendar)),
            "y": difference.to_numpy(),
            "wrong_date": wrong,
            "true_date": true_date,
        }
    ),
)

# 7. CO2 at Mauna Loa, weekly   [ppm]
import statsmodels.api as sm

co2 = sm.datasets.co2.load_pandas().data["co2"]
write(
    "co2",
    pd.DataFrame(
        {
            "date": co2.index.date,
            "t": (co2.index.year + (co2.index.dayofyear - 0.5) / 365.25).round(5),
            "y": co2.to_numpy(),
        }
    ),
)
