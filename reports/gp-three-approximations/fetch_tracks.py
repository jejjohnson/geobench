"""The readings behind the figures, from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/gp-three-approximations/fetch_tracks.py

The same seven satellites and the same ten days as the introduction (`../gp-four-forms/`), and its
reader; here every third reading inside a box of ocean, and not only where a track crosses the ring.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gp-four-forms"))
from fetch_data import DAYS, LATITUDE, SATELLITES, along_track  # noqa: E402


CONFIG = read_settings(__file__)


CENTRE = CONFIG["centre"]  # degrees east: the lowest sea on the ring
HALF_WIDTH, HALF_HEIGHT = CONFIG["half_width"], CONFIG["half_height"]  # km
DEGREE = np.pi * 6371.0 / 180  # km
EVERY = CONFIG["every"]  # one reading in three, about 20 km apart


def in_the_box(satellite):
    """One satellite's readings in the box: km east and north of its centre, days, cm, and the pass."""
    day, latitude, longitude, height = along_track(satellite)
    east = (
        ((longitude - CENTRE + 180) % 360 - 180) * DEGREE * np.cos(np.radians(latitude))
    )
    north = (latitude - LATITUDE) * DEGREE
    inside = (
        (np.abs(east) < HALF_WIDTH)
        & (np.abs(north) < HALF_HEIGHT)
        & (day >= 0)
        & (day < DAYS)
        & np.isfinite(height)
    )
    table = pd.DataFrame(
        dict(
            satellite=satellite,
            day=day,
            east_km=east,
            north_km=north,
            height_cm=100 * height,
        )
    )[inside]
    table.insert(1, "track", (table["day"].diff() > 0.01).cumsum())
    return table[table.groupby("track").cumcount() % EVERY == 0]


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    readings = pd.concat([in_the_box(satellite) for satellite in SATELLITES])
    readings.to_csv(HERE / "data/tracks.csv", index=False, float_format="%.6f")
    print(
        readings.groupby("satellite").agg(
            readings=("day", "size"), tracks=("track", "nunique")
        )
    )
    print(readings.describe())
