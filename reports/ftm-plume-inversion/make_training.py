"""Writes `fits/training.npz`: simulated plumes of 1 kg/s for the network of 20.5, each in
a world of its own, as gas on the cells that the fits use."""

import numpy as np
from balance import MADE
from inversion import HERE, cells
from make_plumes import world

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import eddy_plume_column


CONFIG = read_settings(__file__)


def plume(number):
    """One plume: kg m-2 on the cells."""
    rng = np.random.default_rng([CONFIG["seed"], number])
    here = world(rng)
    gas = eddy_plume_column(
        rng, 1.0, *here, MADE["size"], MADE["cells"], MADE["source"], MADE["rule"]
    )
    return dict(
        number=number, world=list(here), of=dict(gas=cells(gas).astype("float32"))
    )


if __name__ == "__main__":
    made = run_jobs(plume, [(k,) for k in range(CONFIG["count"])])
    np.savez_compressed(
        HERE / "fits/training.npz",
        worlds=np.array([m["world"] for m in made]),
        gas=np.array([m["of"]["gas"] for m in made]),
    )
