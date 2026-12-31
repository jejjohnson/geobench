"""The wind and the air pressure of every winter hour at four places at sea, from ERA5. Run by hand: the result is `data/wind.npz`, kept by DVC.

    cd reports/xev-seven-cases && env PYTHONPATH=../../src:../xev-iberia-cube:../xev-iberia-space-maxima uv run python fetch_wind.py

The hours come from Open-Meteo's open copy, as those of `xev-iberia-cube` do.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fetch_cube import CONFIG as CUBE
from fetch_cube import HOUR, STEP, Bucket, files
from omfiles import OmFileReader

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NAMES = {
    "east": "wind_u_component_10m",
    "north": "wind_v_component_10m",
    "pressure": "pressure_msl",
}


def read(name, file, place, when):
    """The hours of one cell in one file."""
    row, column = (round((v + z) / STEP) for v, z in zip(place, (90, 180), strict=True))
    reader = OmFileReader.from_fsspec(Bucket(), f"{CUBE['hours']}/{name}/{file}.om")
    return np.asarray(reader[row, column, when]).ravel()


if __name__ == "__main__":
    first, last = CONFIG["winters"]
    # from the November before the first winter to the April after each one
    spans = [(pd.Timestamp(y - 1, 11, 25), pd.Timestamp(y, 4, 6)) for y in range(first, last + 1)]
    pieces = [p for span in spans for p in files(*span)]
    with ThreadPoolExecutor(CONFIG["threads"]) as pool:
        asked = {
            (k, p): [pool.submit(read, name, file, place, when) for file, when in pieces]
            for k, name in NAMES.items()
            for p, place in CONFIG["places"].items()
        }
        found = {at: np.concatenate([a.result() for a in some]) for at, some in asked.items()}
    time = np.concatenate([pd.date_range(a, b - HOUR, freq="h").to_numpy() for a, b in spans])
    if any(len(v) != len(time) or not np.isfinite(v).all() for v in found.values()):
        raise ValueError("some hours are missing")
    places = list(CONFIG["places"])
    speed = [np.hypot(found["east", p], found["north", p]) for p in places]
    np.savez_compressed(
        HERE / "data/wind.npz",
        time=time,
        places=places,
        speed=np.array(speed, "f4"),
        east=np.array([found["east", p] for p in places], "f4"),
        pressure=np.array([found["pressure", p] for p in places], "f4"),
    )
    print(len(time), "hours", np.array(speed).max(1), found["pressure", places[0]].min())
