"""Writes `fits/field.npz`: plumes of 1,000 kg/h in the weather of the compressor station,
each with its own eddies, as gas on the cells that the fits use."""

import numpy as np
from balance import MADE
from inversion import HERE
from make_plumes import plume

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    here = MADE["shown"]["station"]
    given = here["wind"], here["depth"], here["strength"]
    made = run_jobs(plume, [(CONFIG["seed"], k, given) for k in range(CONFIG["count"])])
    gas = np.array([m["of"]["gas"] for m in made])
    np.savez_compressed(HERE / "fits/field.npz", gas=gas)
