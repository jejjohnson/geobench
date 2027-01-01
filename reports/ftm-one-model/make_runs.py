"""Writes `fits/runs.npz`: the gas that the grid model makes of each rate alone, in each
picture. The model is linear in the rates, so these runs hold all of it."""

import jax
import jax.numpy as jnp
import numpy as np
from sky import HERE
from window import CELLS, CONFIG as WINDOW, RATES, TIMES, grid_model

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def runs(wind):
    """kg m-2 for 1 kg/s at each rate alone (time, cross, along, rate)."""
    ones = jnp.eye(len(RATES))
    gas = np.asarray(jax.jit(jax.vmap(grid_model(wind).predict))(ones))
    at = np.searchsorted(RATES, TIMES)
    return np.moveaxis(gas[:, at].reshape(len(RATES), len(TIMES), *CELLS), 0, -1)


if __name__ == "__main__":
    winds = np.array(CONFIG["winds"]) * WINDOW["grid"]["wind"]
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/runs.npz",
        winds=winds,
        runs=np.array([runs(float(w)) for w in winds], "float32"),
    )
