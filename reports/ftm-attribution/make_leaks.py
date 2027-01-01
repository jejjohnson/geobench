"""Writes `fits/leaks.npz`: 400 torn plumes of 1 kg/s, which the particle model of the
pages has never seen."""

import numpy as np
from air import HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import eddy_plume_column


CONFIG = read_settings(__file__)
RULE = read_settings(HERE.parent / "ftm-mass-balance/make_plumes.py")["rule"]


def plume(number):
    """The gas of one leak [kg m-2 per kg/s] in its own wind."""
    rng = np.random.default_rng([CONFIG["seed"], number])
    w = CONFIG["worlds"]
    wind, depth = (np.exp(rng.uniform(*np.log(w[k]))) for k in ("wind", "depth"))
    gas = eddy_plume_column(
        rng,
        1.0,
        wind,
        depth,
        rng.uniform(*w["strength"]),
        CONFIG["cell"],
        CONFIG["cells"],
        CONFIG["source"],
        RULE,
    )
    return dict(number=number, wind=wind, of=dict(gas=gas.astype("float32")))


if __name__ == "__main__":
    made = run_jobs(plume, [(k,) for k in range(CONFIG["count"])])
    np.savez_compressed(
        HERE / "fits/leaks.npz",
        gas=np.array([m["of"]["gas"] for m in made]),
        wind=np.array([m["wind"] for m in made]),
    )
