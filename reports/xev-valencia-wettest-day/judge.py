"""Do the ranges hold? Records are made from each fitted law, whose 100-year level is known, and both laws are fitted to them. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from rain import HERE, NAMES, level, log_density, made, on_grid

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")


def interval_of(law):
    """A compiled function from a record to the low end, the median and the high end of its 100-year level."""
    # a coarser grid than that of the fit, since it is used hundreds of times
    grid = on_grid(
        law,
        {
            k: (a[0], a[1], (int(a[2]) + CONFIG["coarser"] - 1) // CONFIG["coarser"])
            for k, a in FIT["grids"][law].items()
        },
    )
    cells, density = [jnp.asarray(grid.cells[k]) for k in NAMES[law]], log_density(law)
    levels, prior, tail = (
        jnp.asarray(level(law, CONFIG["period"], *cells)),
        jnp.asarray(grid.prior),
        (1 - CONFIG["inside"]) / 2,
    )
    order = jnp.argsort(levels)

    @jax.jit
    def interval(y):
        total = jax.lax.scan(lambda t, v: (t + density(v, *cells), None), prior, y)[0]
        w = jax.nn.softmax(total)[order]
        return jnp.interp(
            jnp.array([tail, 0.5, 1 - tail]), jnp.cumsum(w) - 0.5 * w, levels[order]
        )

    return interval


if __name__ == "__main__":
    fits, rng, out = (
        json.loads((HERE / "fits/fit.json").read_text()),
        np.random.default_rng(CONFIG["seed"]),
        {},
    )
    ask = {law: interval_of(law) for law in NAMES}
    for true in NAMES:
        best = fits[true]["best"]
        truth = float(level(true, CONFIG["period"], *best))
        out[true] = dict(truth=truth)
        for n in CONFIG["years"]:
            records = made(true, rng.uniform(size=(CONFIG["records"], n)), *best)
            for law in NAMES:
                low, middle, high = np.array(
                    [ask[law](jnp.asarray(y)) for y in records]
                ).T
                out[true][f"{law}_{n}"] = dict(
                    inside=float(((low <= truth) & (truth <= high)).mean()),
                    above=float((truth > high).mean()),
                    off=float(np.median(middle / truth - 1)),
                    width=float(np.median(high - low)),
                )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
