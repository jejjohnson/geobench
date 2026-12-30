"""Let the lattice travel with the rings: `fits/drift.csv`.

A sea that keeps its shape and moves at a steady speed stands still for a lattice that moves along. So we shift
every reading back by the way the sea has gone since the first day, and fit the same model. The readings are the
same ones, so the scores can be compared. Speed 0, 0 is the model of `fit.py` on a wider lattice.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from model import HERE, H, NX, NY, Tracks, fit, readings
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


WEST, NORTH = CONFIG["west"], CONFIG["north"]  # km a day
DAYS = CONFIG["days"]


def at_speed(job):
    west, north, start = job
    table = readings()
    table["x"] += west * table["day"]
    table["z"] += north * (DAYS - table["day"])
    tracks = Tracks(
        table,
        nx=NX + int(np.ceil(max(WEST) * DAYS / H)),
        ny=NY + int(np.ceil(max(NORTH) * DAYS / H)),
    )
    settings, found = fit(tracks, start=start)
    return dict(
        west=west, north=north, score=-found.fun, ended=found.message, **settings
    )


if __name__ == "__main__":
    start = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(
            pool.map(at_speed, [(*speed, start) for speed in product(WEST, NORTH)])
        )
    table.to_csv(HERE / "fits/drift.csv", index=False, float_format="%.6g")
    print(table.round(2).to_string())
