"""What the scripts of 21.2 share: the times, the leak, and the grid model of a well
that is seen again and again."""

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MINUTE, HOUR = 60.0, 3600.0
FIRST, LAST, STEP = CONFIG["times"]
TIMES = np.arange(FIRST, LAST + 1, STEP) * MINUTE  # of the pictures
RATES = np.arange(-CONFIG["before"], LAST + 1, CONFIG["every"]) * MINUTE  # looked for
LEAK = CONFIG["leak"]
CELLS, SIZE = tuple(CONFIG["cells"]), CONFIG["size"]


def true_rate(t):
    """The leak at some times [kg/h], and halfway where it jumps. The grid model draws
    straight lines between its rates, so this way it lets go of the same gas at the same
    mean time as a leak that jumps."""
    after, before = t - LEAK["from"] * MINUTE, LEAK["to"] * MINUTE - t
    share = np.heaviside(np.minimum(after, before), 0.5)
    return LEAK["usual"] + share * (LEAK["burst"] - LEAK["usual"])


def grid_model(wind):
    """plumax's grid model of the well in a steady wind [m/s]: from a rate at each of
    `RATES` to the gas above each cell at each of them."""
    import jax.numpy as jnp
    from plumax.les_fvm import build_forward

    g, (row, column), (rows, columns) = CONFIG["grid"], CONFIG["source"], CELLS
    return build_forward(
        domain_x=(-column * SIZE, (columns - column) * SIZE, columns),
        domain_y=(-row * SIZE, (rows - row) * SIZE, rows),
        domain_z=(0.0, g["top"], g["layers"]),
        save_times=jnp.asarray(RATES),
        source_location=(0.0, 0.0, g["height"]),
        uniform_wind=(wind, 0.0, 0.0),
        eddy_diffusivity=tuple(g["mixing"]),
        source_radius=g["radius"],
        advection_scheme=g["scheme"],
        solver_kwargs=dict(dt0=g["step"]),
    )
