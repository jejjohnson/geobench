"""Writes `fits/plumes.npz`: simulated plumes of 1,000 kg/h, each in a world of its own,
as gas on the pixels of the desert scene."""

import numpy as np
from balance import HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import eddy_plume_column


CONFIG = read_settings(__file__)
RATE = 1000 / 3600  # kg/s


def world(rng):
    """The wind at 10 m, the depth of the mixed layer and the strength of its eddies."""
    w = CONFIG["worlds"]
    wind, depth = (np.exp(rng.uniform(*np.log(w[k]))) for k in ("wind", "depth"))
    return wind, depth, rng.uniform(*w["strength"])


def plume(seed, number, given):
    """One plume: kg m-2 on the pixels."""
    rng = np.random.default_rng([seed, number])
    here = given or world(rng)
    gas = eddy_plume_column(
        rng,
        RATE,
        *here,
        CONFIG["size"],
        CONFIG["cells"],
        CONFIG["source"],
        CONFIG["rule"],
    )
    return dict(number=number, world=list(here), of=dict(gas=gas.astype("float32")))


if __name__ == "__main__":
    jobs = [(CONFIG["seed"], k, None) for k in range(CONFIG["count"])]
    for one in CONFIG["shown"].values():
        given = one["wind"], one["depth"], one["strength"]
        jobs += [(one["seed"], k, given) for k in range(one["count"])]
    made = run_jobs(plume, jobs)
    worlds = np.array([m["world"] for m in made])
    gas = np.array([m["of"]["gas"] for m in made])
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "fits/plumes.npz", worlds=worlds, gas=gas)
