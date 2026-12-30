"""The Tasman Sea around a lost buoy, from the web into `data/`. Run once; DVC keeps the result.

    pixi run -e records python reports/gp-lost-buoy/fetch_buoys.py

Three public sources, none of which needs an account. Day 0 is 10 November 2023, the last message of the buoy.

- `heights.csv`: the sea level above the geoid from eight altimeters, day -5 to 25, every reading (one a
  second, about 7 km) in the box 150 to 165° E and 40 to 28° S. Jason-3 (`j3n`) is only for the test.
- `buoys.csv`: the position, every six hours from day -3 to 20, of each drifting buoy of NOAA's Global
  Drifter Program that was in the box on day 0 and still had its drogue.
- `land.json`: the coast, from Natural Earth, for the figures.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np
import pandas as pd
from model import DAY0, EAST, HERE, NORTH, SATELLITES, TEST


for folder in ("gp-many-functions", "gp-four-forms"):
    sys.path.append(str(HERE.parent / folder))
from fetch_data import LAND, STORE  # noqa: E402
from fetch_sea import column, read  # noqa: E402


FOLDER = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2023/{}/"


def one_day(raw):
    """What one satellite saw of the box on one day."""
    with netCDF4.Dataset("memory", memory=raw) as nc:
        day, lon, lat, anomaly, mean = (
            np.ma.filled(nc[name][:].astype(float), np.nan)
            for name in ("time", "longitude", "latitude", "sla_unfiltered", "mdt")
        )
    table = pd.DataFrame(
        dict(
            day=day - (DAY0 - pd.Timestamp("1950-01-01")).days,
            lon=lon,
            lat=lat,
            height_cm=100 * (anomaly + mean),
        )
    )
    return table[
        table["lon"].between(*EAST)
        & table["lat"].between(*NORTH)
        & table["day"].between(-5, 25)
    ].dropna()


def heights():
    tables = []
    for satellite in (*SATELLITES, TEST):
        keys = []
        for month in ("11", "12"):
            keys += re.findall(
                r"<Key>(.*?)</Key>",
                read(
                    f"{STORE}?list-type=2&prefix={FOLDER.format(satellite, month)}"
                ).decode(),
            )
        keys = sorted(
            key for key in keys if "20231104" < key.split("_")[-2] < "20231206"
        )
        with ThreadPoolExecutor(
            12
        ) as pool:  # netCDF4 is not safe in threads, so only the download is
            raw = list(pool.map(lambda key: read(f"{STORE}/{key}"), keys))
        tables.append(
            pd.concat([one_day(day) for day in raw]).assign(satellite=satellite)
        )
    table = pd.concat(tables, ignore_index=True)
    table["pass"] = (
        (table["day"].diff().abs() > 0.01)
        | (table["satellite"] != table["satellite"].shift())
    ).cumsum() - 1
    return table


def buoys():
    begin = DAY0.timestamp()
    last = np.cumsum(column("rowsize").astype(int))
    first, name, lost = np.r_[0, last[:-1]], column("WMO"), column("drogue_lost_date")
    alive = np.flatnonzero(
        (column("start_date") <= begin) & ~(column("end_date") < begin)
    )
    spans = [(first[i], last[i]) for i in alive]
    values = {key: column(key, spans) for key in ("time", "lon", "lat")}
    parts = []
    for i, (a, b) in zip(alive, spans, strict=True):
        table = pd.DataFrame({key: value[a:b] for key, value in values.items()})
        table["day"], table["lon"] = (
            (table.pop("time") - begin) / 86400,
            table["lon"] % 360,
        )
        now = table[table["day"].abs() < 0.01]
        if (
            len(now)
            and now["lon"].between(*EAST).all()
            and now["lat"].between(*NORTH).all()
            and not lost[i] < begin
        ):
            table["drogue"] = ~(lost[i] < begin + 86400 * table["day"])
            parts.append(
                table[table["day"].between(-3.01, 20.01)].assign(buoy=int(name[i]))
            )
    return pd.concat(parts)[["buoy", "day", "lon", "lat", "drogue"]]


def land():
    """The parts of the coast near the box, as lists of (lon, lat)."""
    out = []
    for feature in json.loads(read(LAND))["features"]:
        shape = feature["geometry"]
        for polygon in (
            [shape["coordinates"]]
            if shape["type"] == "Polygon"
            else shape["coordinates"]
        ):
            line = np.array(polygon[0])
            near = (
                (line[:, 0] > 146)
                & (line[:, 0] < 168)
                & (line[:, 1] > -43)
                & (line[:, 1] < -25)
            )
            if near.sum() > 3:
                out.append(line[near].round(2).tolist())
    return out


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/land.json").write_text(
        json.dumps(land(), separators=(",", ":")) + "\n"
    )
    for name, table in (("heights", heights()), ("buoys", buoys())):
        table.to_csv(HERE / f"data/{name}.csv", index=False, float_format="%.5f")
        print(
            name,
            len(table),
            table.describe().loc[["min", "max"]].round(2).to_string(),
            sep="\n",
        )
