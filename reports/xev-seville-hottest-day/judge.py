"""Does the interval hold? Records are made from the fitted law, whose 100-year level is known, and fitted again. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob, gev_return_level
from seville import HERE, Grid

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")


if __name__ == "__main__":
    best, rng = (
        json.loads((HERE / "fits/fit.json").read_text())["best"],
        np.random.default_rng(CONFIG["seed"]),
    )
    T, tail = float(CONFIG["period"]), (1 - CONFIG["inside"]) / 2
    # a coarser grid than that of the fit, since it is used hundreds of times
    grid = Grid(
        **{k: (a[0], a[1], (int(a[2]) + 1) // 2) for k, a in FIT["grid"].items()}
    )
    cells = [jnp.asarray(a) for a in (grid.location, grid.scale, grid.shape)]
    levels = gev_return_level(T, *cells)
    order, prior = jnp.argsort(levels), jnp.asarray(grid.prior)
    truth, out = float(gev_return_level(T, *best)), {}

    @jax.jit
    def interval(y):
        w = jax.nn.softmax(
            jax.lax.map(lambda v: gev_log_prob(v, *cells), y).sum(0) + prior
        )[order]
        return jnp.interp(
            jnp.array([tail, 0.5, 1 - tail]), jnp.cumsum(w) - 0.5 * w, levels[order]
        )

    for n in CONFIG["years"]:
        made = np.asarray(
            gev_icdf(jnp.asarray(rng.uniform(size=(CONFIG["records"], n))), *best)
        )
        found = np.array([interval(jnp.asarray(y)) for y in made])
        inside = (found[:, 0] <= truth) & (truth <= found[:, 2])
        out[str(n)] = dict(
            inside=float(inside.mean()),
            above=float((truth > found[:, 2]).mean()),
            width=float(np.median(found[:, 2] - found[:, 0])),
            highest_seen=float((made.max(1) < truth).mean()),
        )
    (HERE / "fits/judged.json").write_text(
        json.dumps(dict(truth=truth, **out), indent=1)
    )
    print(truth, json.dumps(out, indent=1))
