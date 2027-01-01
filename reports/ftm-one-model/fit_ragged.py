"""Writes `fits/ragged.npz`: a smooth plume fitted to the light of each ragged plume of
`make_fine.py`, in the three ways of `sky.WAYS`."""

import jax.numpy as jnp
import numpy as np
from sky import HERE, WAYS, Sky, fit_ways

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PARTS = 8


def part(number):
    """Every eighth plume: for each way the gas in a metre of way, its bar and how torn
    the plume is."""
    sky, rows = Sky(), []
    with np.load(HERE / "fits/fine.npz") as f:
        gas, rates = f["gas"], f["rates"]
    for i in range(number, len(rates), PARTS):
        rng = np.random.default_rng([CONFIG["seed"], i])
        if gas[i].max() * rates[i] > sky.gas[-1] * sky.unit:
            raise ValueError(f"plume {i} holds more gas than the light table")
        light = np.asarray(sky.light.spectra(jnp.array(gas[i] * rates[i])))
        seen = jnp.array((light + sky.piece(rng)) @ np.asarray(sky.light.basis))
        found = fit_ways(sky.light, seen)
        rows.append([[found[w][k] for k in ("line", "bar", "own")] for w in WAYS])
    return dict(number=number, rows=rows)


if __name__ == "__main__":
    made = run_jobs(part, [(k,) for k in range(PARTS)])
    whole = np.empty((sum(len(m["rows"]) for m in made), len(WAYS), 3))
    for m in made:
        whole[m["number"] :: PARTS] = m["rows"]
    np.savez_compressed(HERE / "fits/ragged.npz", found=whole)
