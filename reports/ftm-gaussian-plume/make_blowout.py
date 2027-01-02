"""Writes `fits/blowout.npz`: pictures of a pipeline that has burst, each at another moment
of the same torn wind, as seen from above."""

import numpy as np
from grass import HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import eddy_plume_column


CONFIG = read_settings(__file__)


def picture(number):
    """The gas over the ground   [kg m-2], the wind from left to right."""
    c = CONFIG
    rng = np.random.default_rng([c["seed"], number])
    air = c["wind"], c["depth"], c["strength"]
    gas = eddy_plume_column(
        rng, c["rate"] / 3600, *air, c["size"], c["cells"], c["source"], c["rule"]
    )
    return dict(number=number, of=dict(gas=gas.astype("float32")))


if __name__ == "__main__":
    made = run_jobs(picture, [(k,) for k in range(CONFIG["count"])])
    gas = np.array([m["of"]["gas"] for m in made])
    np.savez_compressed(HERE / "fits/blowout.npz", gas=gas)
    print(gas.shape, gas.sum((1, 2)).mean())
