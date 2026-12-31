"""The nights of Zaragoza airport, from NOAA and AEMET, and the Ebro at Zaragoza, from the yearbook of Spain's gauges. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-ebro-minima && env PYTHONPATH=../../src uv run python fetch_data.py

AEMET's table is in the project's storage, so the AZURE_STORAGE_* variables have to be set (`.env.example`). NOAA's
GHCN-Daily and the ministry's yearbook (MITECO, 136 MB, all of Spain) need no login.
"""

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NOAA = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"


def nights():
    """The lowest temperature of each day, °C, from NOAA. A month that NOAA lacks has one value: its coldest night, from AEMET."""
    days = pd.read_csv(io.BytesIO(download(NOAA.format(CONFIG["noaa"]))), dtype=str)
    days = days[(days.ELEMENT == "TMIN") & days.Q_FLAG.isna()]
    noaa = pd.Series(
        days.DATA_VALUE.astype(float).to_numpy() / 10, pd.to_datetime(days.DATE)
    )
    months = pd.read_parquet(
        io.BytesIO(read_stored(CONFIG["aemet"])),
        columns=["station_id", "temperature_min", "temperature_min_date"],
    )
    months = months[months.station_id == CONFIG["station"]].dropna()
    aemet = pd.Series(
        months.temperature_min.to_numpy(), pd.to_datetime(months.temperature_min_date)
    )
    count = noaa.groupby(noaa.index.to_period("M")).size()
    there = count.reindex(aemet.index.to_period("M"), fill_value=0).to_numpy()
    lacking = aemet[there < CONFIG["days_at_least"]]
    table = pd.concat(
        [
            pd.DataFrame(dict(lowest=noaa, source="noaa")),
            pd.DataFrame(dict(lowest=lacking, source="aemet")),
        ]
    )
    table = table[~table.index.duplicated(keep="last")].sort_index()
    return table.loc[slice(*CONFIG["nights"])]


def river(archive):
    """The mean flow of each day, m³/s, and the height of the water on the staff, m, as the yearbook of gauges has them."""
    with zipfile.ZipFile(archive) as z:
        table = pd.read_csv(z.open("EBRO/afliq.csv"), sep=";")
    table = table[table.indroea == CONFIG["gauge"]]
    table.index = pd.to_datetime(table.fecha, format="%d/%m/%Y")
    table = table.sort_index().loc[slice(*CONFIG["days"])]
    return pd.DataFrame(dict(flow=table.caudal, height=table.altura)).dropna(
        subset="flow"
    )


if __name__ == "__main__":
    # a copy of the yearbook that is already here can be given by its path
    archive = (
        Path(sys.argv[1]).read_bytes() if sys.argv[1:] else download(CONFIG["river"])
    )
    if hashlib.md5(archive).hexdigest() != CONFIG["river_md5"]:
        raise ValueError(
            "this is not the edition of the yearbook that the report was made with"
        )
    (HERE / "data").mkdir(exist_ok=True)
    for name, table in {
        "nights": nights(),
        "river": river(io.BytesIO(archive)),
    }.items():
        table.to_csv(
            HERE / f"data/{name}.csv", index_label="day", date_format="%Y-%m-%d"
        )
        print(
            name,
            len(table),
            "days,",
            int(table.iloc[:, 0].isna().sum()),
            "without a value",
        )
