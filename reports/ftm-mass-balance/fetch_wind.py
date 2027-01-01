"""Writes `data/wind.json`: the wind over the desert of chapter 12 in ERA5, at 10 and
100 m, and the depth of its mixed layer. Not a stage: `data.dvc` holds what it wrote."""

import datetime
import json
import sys
from pathlib import Path

import numcodecs
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
sys.path.append(str(HERE.parent / "ftm-matched-filter"))

from scene import read_scene


def cells(variable, hour, latitude, longitude):
    """ERA5's numbers in the cells around a place."""
    since = datetime.datetime.fromisoformat(hour) - datetime.datetime(1900, 1, 1)
    url = f"{CONFIG['store']}/{variable}/{int(since.total_seconds() // 3600)}.0.0"
    field = np.frombuffer(numcodecs.Blosc().decode(download(url)), "<f4")
    field = field.reshape(721, 1440)  # quarter degrees, from 90 N
    row, column = round((90 - latitude) * 4), round(longitude % 360 * 4)
    n = CONFIG["around"]
    return field[row - n : row + n + 1, column - n : column + n + 1].astype(float)


if __name__ == "__main__":
    data = read_scene("desert", 2110, 2120)
    place = float(data.latitude.mean()), float(data.longitude.mean())
    out = dict(hours=CONFIG["hours"], place=place)
    got = {
        name: np.array([cells(v, h, *place) for h in CONFIG["hours"]])
        for name, v in CONFIG["variables"].items()
    }
    n = CONFIG["around"]
    for name, (a, b) in {
        "wind": ("east", "north"),
        "wind_100": ("east_100", "north_100"),
    }.items():
        speed = np.hypot(got[a], got[b])
        out[name] = speed[:, n, n].tolist()  # m/s above the scene, at each hour
        out[f"{name}_around"] = [[float(s.min()), float(s.max())] for s in speed]
    out["from"] = (np.rad2deg(np.arctan2(-got["east"], -got["north"])) % 360)[
        :, n, n
    ].tolist()
    out["depth"] = got["depth"][:, n, n].tolist()
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/wind.json").write_text(json.dumps(out, indent=1))
