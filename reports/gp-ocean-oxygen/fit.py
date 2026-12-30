"""The settings with the highest score on all bottles but every tenth cruise, about 15 minutes on four cores.

    python reports/gp-ocean-oxygen/fit.py

The size is not fitted: it is the standard deviation of the oxygen around the mean profile. A bottle and its 30
neighbours lie so close together that they cannot tell a larger size from a longer reach (Matérn-3/2 looks the same to them
as long as size² / reach³ stays the same), and with a free size both run away without an end.

The neighbours depend on the settings and the settings on the neighbours, so: find the neighbours, fit, and again, until
no setting moves by more than 2 %. Writes `fits/settings.json`.
"""

import json
import time

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import model
import numpy as np
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ROUNDS, STILL = CONFIG["rounds"], CONFIG["still"]


def climb(start, x, y, near):
    """L-BFGS on the logarithms of all settings but the size, with the neighbours fixed."""
    slopes = jax.jit(
        jax.value_and_grad(
            lambda logs: (
                -model.score(
                    start | dict(zip(model.FITTED, jnp.exp(logs), strict=True)),
                    x,
                    y,
                    near,
                )
            )
        )
    )

    def go(logs):
        value, slope = slopes(jnp.asarray(logs))
        print(round(float(value), 1), np.exp(logs).round(2).tolist(), flush=True)
        return float(value), np.asarray(slope)

    found = minimize(
        go,
        np.log([start[name] for name in model.FITTED]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-8, gtol=1.0),
    )
    return start | dict(
        zip(model.FITTED, np.exp(found.x).tolist(), strict=True)
    ), -float(found.fun)


if __name__ == "__main__":
    bottles = model.load()
    seen = bottles.where(~model.hidden(bottles))
    mean = model.profile(seen)
    x, y = seen.x, seen.oxygen - np.interp(seen.depth, model.LEVELS, mean)
    theta, rounds = dict(size=float(y.std())) | model.GUESS, []
    for _ in range(ROUNDS):
        begin = time.perf_counter()
        order = model.spread_out(theta, x)
        ordered, ready = jnp.asarray(x[order]), time.perf_counter()
        near = gl.vecchia_neighbors(
            model.kernel(theta), ordered, num_neighbors=model.NEIGHBOURS
        ).block_until_ready()
        found = time.perf_counter()
        new, best = climb(theta, ordered, jnp.asarray(y[order]), near)
        rounds.append(new | dict(score=best))
        # the seconds stay out of the file: every other stage depends on it
        seconds = dict(
            order=ready - begin,
            neighbours=found - ready,
            fit=time.perf_counter() - found,
        )
        print(
            "round",
            rounds[-1],
            {name: round(value, 1) for name, value in seconds.items()},
            flush=True,
        )
        moved = max(abs(np.log(new[name] / theta[name])) for name in model.FITTED)
        theta = new
        if moved < STILL:
            break
    out = dict(
        settings=theta,
        guess=dict(size=theta["size"]) | model.GUESS,
        bottles=len(bottles.lon),
        used=len(y),
        profile=mean.tolist(),
        rounds=rounds,
    )
    (model.HERE / "fits/settings.json").write_text(json.dumps(out, indent=1) + "\n")
