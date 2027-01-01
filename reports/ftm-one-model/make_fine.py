"""Writes `fits/fine.npz`: ragged plumes of chapter 19's kind in pixels a third as wide,
so that there is something inside a pixel."""

import numpy as np
from balance import MADE
from make_plumes import world
from sky import CONFIG as SKY, HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import eddy_plume_column


CONFIG = read_settings(__file__)


def plume(number):
    """One plume of 1 kg/h in a world of its own, kg m-2, and that world."""
    rng = np.random.default_rng([CONFIG["seed"], number])
    weather = world(rng)
    n, (top, bottom), (left, right) = SKY["fine"], *SKY["frame"].values()
    gas = eddy_plume_column(
        rng,
        1 / 3600,
        *weather,
        MADE["size"] / n,
        ((bottom - top) * n, (right - left) * n),
        ((MADE["source"][0] - top) * n, (MADE["source"][1] - left) * n),
        MADE["rule"],
    )
    return dict(gas=gas.astype("float32"), world=weather)


if __name__ == "__main__":
    made = run_jobs(plume, [(k,) for k in range(CONFIG["count"])])
    rng = np.random.default_rng([CONFIG["seed"], CONFIG["count"]])
    rates = np.exp(rng.uniform(*np.log(CONFIG["rates"]), CONFIG["count"]))
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/fine.npz",
        gas=[m["gas"] for m in made],
        worlds=[m["world"] for m in made],
        rates=rates,
    )
