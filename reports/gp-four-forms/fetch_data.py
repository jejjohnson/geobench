"""The readings and the coastlines behind the figures, from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/gp-four-forms/fetch_data.py

Sea level: Copernicus Marine, SEALEVEL_GLO_PHY_L3_MY_008_062 (unfiltered along-track anomalies, no
account needed). Land: Natural Earth 1:50m, public domain.
"""

import json
import re
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DATA = Path(__file__).resolve().parent / "data"
STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
FOLDER = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2024/02/"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
SATELLITES = CONFIG["satellites"]
LATITUDE = CONFIG["latitude"]
START, DAYS = (
    pd.Timestamp(CONFIG["start"]),
    CONFIG["days"],
)  # one repeat cycle of Jason-3
NAMES = ("time", "latitude", "longitude", "sla_unfiltered")


def along_track(satellite):
    """Time (days from START), latitude, longitude and height (m) of every reading, 4 to 15 February."""
    with urllib.request.urlopen(
        f"{STORE}?list-type=2&prefix={FOLDER.format(satellite)}"
    ) as answer:
        keys = sorted(re.findall(r"<Key>(.*?)</Key>", answer.read().decode()))
    days = []
    with tempfile.TemporaryDirectory() as folder:
        for key in keys[3:15]:
            file = Path(folder) / Path(key).name
            urllib.request.urlretrieve(f"{STORE}/{key}", file)
            with xr.open_dataset(file, decode_times=False) as day:
                days.append(
                    np.stack([day[name].values.astype(float) for name in NAMES])
                )
    time, *rest = np.concatenate(days, axis=1)
    return time - (START - pd.Timestamp("1950-01-01")).days, *rest


def crossings(satellite):
    """Where one satellite crosses the ring, between two readings a second apart."""
    time, latitude, longitude, height = along_track(satellite)
    k = np.flatnonzero(
        (np.diff(np.sign(latitude - LATITUDE)) != 0) & (np.diff(time) * 86400 < 3)
    )
    w = (LATITUDE - latitude[k]) / (latitude[k + 1] - latitude[k])
    turn = (longitude[k + 1] - longitude[k] + 180) % 360 - 180
    table = pd.DataFrame(
        dict(
            satellite=satellite,
            day=time[k] + w * (time[k + 1] - time[k]),
            longitude=(longitude[k] + w * turn) % 360,
            height_cm=100 * (height[k] + w * (height[k + 1] - height[k])),
            northward=latitude[k + 1] > latitude[k],
        )
    )
    return table[
        (table["day"] >= 0) & (table["day"] < DAYS) & table["height_cm"].notna()
    ]


def coastlines():
    """The land south of 22° S, as rings of longitude and latitude."""
    with urllib.request.urlopen(LAND) as answer:
        features = json.load(answer)["features"]
    rings = []
    for shape in (feature["geometry"] for feature in features):
        polygons = (
            shape["coordinates"]
            if shape["type"] == "MultiPolygon"
            else [shape["coordinates"]]
        )
        rings += [
            polygon[0] for polygon in polygons if min(p[1] for p in polygon[0]) <= -22
        ]
    return rings


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    readings = pd.concat([crossings(satellite) for satellite in SATELLITES])
    readings.to_csv(DATA / "crossings.csv", index=False, float_format="%.6f")
    (DATA / "land.json").write_text(json.dumps(coastlines()), encoding="utf-8")
    print(readings["satellite"].value_counts(sort=False))
