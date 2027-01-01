"""Writes `fits/pictures.npz`: what a leak of 1 kg/s in each part of the three hours
puts into each picture, in 64 worlds of torn gas."""

import numpy as np
from balance import MADE
from sky import HERE
from window import CELLS, CONFIG as WINDOW, LEAK, MINUTE, RATES, SIZE, TIMES

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_pictures import eddy_pictures


CONFIG = read_settings(__file__)
PARTS = [RATES[0], LEAK["from"] * MINUTE, LEAK["to"] * MINUTE, RATES[-1]]


def world(number):
    """The pictures of one world, kg m-2 for each kg/s (time, part, cross, along)."""
    w = CONFIG["world"]
    gas = eddy_pictures(
        np.random.default_rng([CONFIG["seed"], number]),
        TIMES,
        PARTS,
        w["wind"],
        w["depth"],
        w["strength"],
        SIZE,
        CELLS,
        tuple(WINDOW["source"]),
        MADE["rule"],
    )
    return dict(number=number, of=dict(gas=gas.astype("float32")))


if __name__ == "__main__":
    made = run_jobs(world, [(k,) for k in range(CONFIG["count"])])
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/pictures.npz", gas=np.array([m["of"]["gas"] for m in made])
    )
