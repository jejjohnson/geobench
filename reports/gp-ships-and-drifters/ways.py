"""One model, written in three ways, for the ships and for the drifters. And the ships again with heavy tails.

Writes `fits/ways.json` (what each run cost and what it found) and `fits/ways.npz` (draws, and curves of the sea).
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from model import DAYS, HERE, PRIOR, SETTINGS, curve, gp, readings, sample

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NEW = np.arange(1, DAYS + 1.01, CONFIG["new_step"])
TAILS = CONFIG["tails"]  # degrees of freedom


def score(theta, d):
    """log p(y | settings) + log p(log settings), up to a constant."""
    days, y = d
    penalty = (
        sum(
            ((jnp.log(theta[k]) - np.log(PRIOR[k][0])) / PRIOR[k][1]) ** 2
            for k in SETTINGS[1:]
        )
        + ((theta["mean"] - PRIOR["mean"][0]) / PRIOR["mean"][1]) ** 2
    )
    return gp(theta, days).log_marginal(y, theta["noise"] ** 2) - 0.5 * penalty


def best(d):
    """The one best setting, in the logarithms."""
    open_ = lambda q: (
        {"mean": q[0]}
        | {k: jnp.exp(v) for k, v in zip(SETTINGS[1:], q[1:], strict=True)}
    )
    value = jax.jit(jax.value_and_grad(lambda q: -score(open_(q), d)))
    start = [24.0, *(np.log(PRIOR[k][0]) for k in SETTINGS[1:])]
    found = so.minimize(value, start, jac=True, method="L-BFGS-B")
    return {k: float(v) for k, v in open_(found.x).items()}


def average(draws, d, every=10):
    """The curves of many settings, averaged. Mean, and the two parts of the variance."""
    some = {k: jnp.asarray(draws[k].reshape(-1)[::every]) for k in SETTINGS}
    m, v = jax.vmap(lambda t: curve(t, *map(jnp.asarray, d.T), jnp.asarray(NEW)))(some)
    return np.stack([m.mean(0), v.mean(0), m.var(0)])


if __name__ == "__main__":
    said, kept = {}, {"new": NEW}
    for name, d in readings().items():
        kept[name] = d
        for way in ("marginal", "centred", "noncentred"):
            draws, said[f"{name}_{way}"] = sample(way, d)
            for k, v in draws.items():
                kept[f"{name}_{way}_{k}"] = v[:, ::2].astype(np.float32)
            if way == "marginal":
                kept[f"{name}_average"] = average(draws, d)
        theta = best(tuple(map(jnp.asarray, d.T)))
        said[f"{name}_best"] = theta
        kept[f"{name}_best"] = np.stack(
            curve(theta, *map(jnp.asarray, d.T), jnp.asarray(NEW))
        )
    for way in ("centred", "noncentred"):
        draws, said[f"tails_{way}"] = sample(way, kept["ships"], TAILS)
        # the sea at new days: given f on the days of the readings, the noise plays no role
        some = {
            k: jnp.asarray(draws[k].reshape(-1, *draws[k].shape[2:])[::10])
            for k in (*SETTINGS, "f")
        }
        days = jnp.asarray(kept["ships"][:, 0])
        m, v = jax.vmap(
            lambda t: (
                gp(t, days)
                .condition(t["f"], jnp.asarray(1e-8))
                .predict(jnp.asarray(NEW)[:, None])
            )
        )(some)
        kept[f"tails_{way}"] = np.stack([m.mean(0), v.mean(0), m.var(0)])
        kept[f"tails_{way}_f"] = draws["f"][:, ::2].astype(np.float32)
    # the ships against the drifters' daily means, which they have never seen
    truth, noon = kept["drifters"][:, 1], np.searchsorted(NEW, kept["drifters"][:, 0])
    said["judge"] = {}
    for name, (m, v) in dict(
        best=kept["ships_best"],
        average=(kept["ships_average"][0], kept["ships_average"][1:].sum(0)),
        tails=(kept["tails_noncentred"][0], kept["tails_noncentred"][1:].sum(0)),
    ).items():
        m, v = m[noon], v[noon]
        off = m - truth
        nats = -0.5 * off**2 / v - 0.5 * np.log(2 * np.pi * v)
        said["judge"][name] = dict(
            error=float(np.sqrt((off**2).mean())),
            bias=float(off.mean()),
            sd=float(np.sqrt(v).mean()),
            inside=int((abs(off) < 2 * np.sqrt(v)).sum()),
            nats=float(nats.mean()),
        )
    ships = kept["ships"]
    said["judge"]["ship_reading"] = float(
        np.sqrt(
            (
                (ships[:, 1] - np.interp(ships[:, 0], kept["drifters"][:, 0], truth))
                ** 2
            ).mean()
        )
    )
    print(said["judge"], said["ships_best"], said["drifters_best"])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/ways.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / "fits/ways.npz", **kept)
