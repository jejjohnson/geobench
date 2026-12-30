"""The five small records, checked against the sums in the settings and cut to what the stages read.

pixi run dvc repro reports/new-methods-small-records/dvc.yaml:fetch_data
"""

import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.core.download import download
from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
OUT = Path(__file__).parent / "data"

# our names for the ship's columns, which are the same in the files of all three years
SHIP = {
    "DATE_UTC__ddmmyyyy": "day",
    "TIME_UTC_hh:mm:ss": "clock",
    "LAT_dec_degree": "lat",
    "LONG_dec_degree": "lon",
    "SST_C": "temperature",
    "fCO2_SW@SST_uatm": "pressure",
    "WOCE_QC_FLAG": "flag",
}


def fetched(url, sha256):
    content = download(url)
    found = hashlib.sha256(content).hexdigest()
    if found != sha256:
        raise ValueError(f"{url} has changed: its sha256 is {found}")
    return content


def sheet(entry, columns):
    """The good rows of a BATS table, with our names for its columns."""
    table = pd.read_excel(io.BytesIO(fetched(**entry)), sheet_name="data")
    # 2 is "good"; the lost and the doubtful bottles have other flags
    return table.loc[table.niskin_flag == 2, list(columns)].rename(columns=columns)


def km_away(lat, lon):
    return np.linalg.norm(local_map(lat, lon, CONFIG["station"]), axis=-1)


def moored(content):
    table = pd.read_csv(io.BytesIO(content), skiprows=[1])
    good = table[(table.xCO2_SW_QF == 2) & (table.fCO2_SW_sat > 0)]
    time = pd.to_datetime(good.Date + " " + good.Time, format="%m/%d/%Y %H:%M")
    return pd.DataFrame(
        dict(
            time=time, source="mooring", temperature=good.SST, pressure=good.fCO2_SW_sat
        )
    )


def underway(content):
    lines = content.decode("latin1").splitlines()
    header = next(
        k for k, line in enumerate(lines) if line.lower().startswith("expocode,")
    )
    table = pd.read_csv(io.StringIO("\n".join(lines[header:])), dtype=str)[
        list(SHIP)
    ].rename(columns=SHIP)
    time = pd.to_datetime(table.day.str.zfill(8) + table.clock, format="%d%m%Y%H:%M:%S")
    numbers = table[["lat", "lon", "temperature", "pressure", "flag"]].astype(float)
    good = (
        (numbers.flag == 2)
        & (numbers.pressure > 0)
        & (km_away(numbers.lat, numbers.lon) < CONFIG["near"])
    )
    return pd.DataFrame(
        dict(
            time=time,
            source="ship",
            temperature=numbers.temperature,
            pressure=numbers.pressure,
        )
    )[good]


def main():
    OUT.mkdir(exist_ok=True)
    where = dict(time="time", lat="lat", lon="lon", depth="depth")
    bottles = sheet(
        CONFIG["bottles"],
        where
        | dict(
            temp="temperature",
            salinity="salinity",
            CO2="carbon",
            alkalinity="alkalinity",
        ),
    )
    pigments = sheet(CONFIG["pigments"], where | dict(pigment14="chlorophyll"))
    tables = {
        "bottles": bottles[bottles.depth <= CONFIG["surface"]].dropna(
            subset="temperature"
        ),
        "pigments": pigments[pigments.depth <= CONFIG["surface"]].dropna(),
        "production": sheet(CONFIG["production"], where | dict(pp="growth")).dropna(),
    }
    with ThreadPoolExecutor(4) as pool:
        parts = [
            part
            for name, read in (("mooring", moored), ("ship", underway))
            for part in pool.map(
                lambda one, read=read: read(fetched(CONFIG["ocads"] + one[0], one[1])),
                CONFIG[name].items(),
            )
        ]
    tables["pressures"] = pd.concat(parts).sort_values("time")
    tables["markets"] = pd.read_csv(io.BytesIO(fetched(**CONFIG["markets"]))).drop(
        columns="rownames"
    )
    warmth, forcing = (
        pd.read_csv(io.BytesIO(fetched(**CONFIG[name])))
        for name in ("temperature", "forcing")
    )
    warmth, forcing = (
        table.assign(year=table.timebound_lower).set_index("year")
        for table in (warmth, forcing)
    )
    tables["climate"] = (
        pd.DataFrame(dict(temperature=warmth.GMST, forcing=forcing.total))
        .dropna()
        .reset_index()
    )
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:<11} {len(table):>6} rows")


if __name__ == "__main__":
    main()
