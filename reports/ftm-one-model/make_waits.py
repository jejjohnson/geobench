"""Writes `fits/waits.npz`: torn gas of a steady leak, seen again every minute, so that
we can ask how fast two pictures forget each other."""

import numpy as np
from balance import MADE
from sky import HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_pictures import eddy_pictures


CONFIG = read_settings(__file__)
FIRST, LAST, STEP = CONFIG["times"]
TIMES = np.arange(FIRST, LAST + 1, STEP) * 60.0  # s


def world(number):
    """The gas in each metre of way downwind, kg m-1 for a leak of 1 kg/s (time,
    along)."""
    w = CONFIG["world"]
    gas = eddy_pictures(
        np.random.default_rng([CONFIG["seed"], number]),
        TIMES,
        [-60.0 * CONFIG["before"], TIMES[-1]],
        w["wind"],
        w["depth"],
        w["strength"],
        CONFIG["size"],
        tuple(CONFIG["cells"]),
        tuple(CONFIG["source"]),
        MADE["rule"],
    )
    return dict(number=number, gas=(gas[:, 0].sum(1) * CONFIG["size"]).tolist())


if __name__ == "__main__":
    made = run_jobs(world, [(k,) for k in range(CONFIG["count"])])
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/waits.npz", line=np.array([m["gas"] for m in made]), times=TIMES
    )
