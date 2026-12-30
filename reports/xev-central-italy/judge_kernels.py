"""Can a record tell a power law from an exponential? Made records with a known kernel, and both kernels fitted to each. Writes `fits/kernels_judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from quakes import CONFIG as KEPT, HERE, log_likelihood, make, padded, triple
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FITTED = ("exponential", "power")


def loss_of(kernel, window):
    """The loss of one kernel and its gradient, compiled once for all the records of one length."""
    start = np.log(np.array(KEPT["start_at"][kernel]))

    @jax.jit
    def loss(q, times):
        prior = 0.5 * (((q - start) / KEPT["reach"]) ** 2).sum()
        return prior - log_likelihood(kernel, jnp.exp(q), times, 0.0, window)

    slope = jax.jit(jax.value_and_grad(loss))

    def fit(times):
        """The most likely numbers and their log-likelihood."""
        found = minimize(
            lambda q: [np.asarray(v) for v in slope(q, times)], start, jac=True
        )
        prior = 0.5 * (((found.x - start) / KEPT["reach"]) ** 2).sum()
        return np.exp(found.x), prior - found.fun

    return fit


if __name__ == "__main__":
    rng, out = np.random.default_rng(CONFIG["seed"]), {}
    for truth, p in CONFIG["truth"].items():
        out[truth] = {}
        for days, room in zip(CONFIG["days"], CONFIG["room"], strict=True):
            copy, time = make(truth, p, 0.0, days, CONFIG["records"], rng)
            # the filler is after the end of the record, where the likelihood doesn't look
            times, mask = padded(copy, time, CONFIG["records"], room, days + 1)
            found = {}
            for kernel in FITTED:
                fit = loss_of(kernel, float(days))
                numbers, scores = zip(*(fit(row) for row in times), strict=True)
                found[kernel] = np.array(numbers), np.array(scores)
            better = found["power"][1] - found["exponential"][1]
            better = better if truth == "power" else -better
            out[truth][days] = dict(
                events=float(mask.sum(1).mean()),
                right=float((better > CONFIG["clear"]).mean()),
                wrong=float((better < -CONFIG["clear"]).mean()),
                children={k: triple(v[0][:, 1]) for k, v in found.items()},
            )
            print(truth, days, out[truth][days], flush=True)
    (HERE / "fits/kernels_judged.json").write_text(json.dumps(out, indent=1))
