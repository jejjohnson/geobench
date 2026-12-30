"""Eleven depths of a cast: oxygen that can't be negative, and density that can't fall with depth.

    pixi run dvc repro reports/gp-red-tide/dvc.yaml:casts

The profiles are the CTD's. A fit sees eleven of the 200 depths, as from an old cast with eleven bottles, and is judged on
the others. The settings are shared by all stations. The kernel is Matérn-5/2 in log(depth + 50 m), because the thermocline is
near the surface and thin.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.special import log_ndtr
from model import HERE, NODES, WEIGHTS, elsewhere, gaussian, score, top
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SEEN = np.array(CONFIG["seen"])  # m
POOR = CONFIG["poor"]  # µmol/kg: the stations for the oxygen reach a value below this
SOFT = CONFIG["soft"]  # µmol/kg: where the softplus bends
NOISE = CONFIG["noise"]
STEEP = CONFIG[
    "steep"
]  # how sharp the line between a rising and a falling density is, kg/m³ per unit of log depth
RISES = CONFIG["rises"]  # the "reading" of a place that only says: rising
STEPS = CONFIG["steps"]  # places that say it


def squeeze(depth):
    return np.log(np.asarray(depth) + 50.0)


def matern(a, da, b, db, reach):
    """cov of f or of its slope (da, db) at a and b, for size 1."""
    d, c = a[:, None] - b[None], jnp.sqrt(5.0) / reach
    u = c * abs(d)
    e = jnp.exp(-u)
    one = c**2 / 3 * d * (1 + u) * e
    both = c**2 / 3 * (1 + u - u**2) * e
    return jnp.where(
        da[:, None] & db[None],
        both,
        jnp.where(db[None], one, jnp.where(da[:, None], -one, (1 + u + u**2 / 3) * e)),
    )


def soft(f):
    """Above zero for every f, and f itself far from zero."""
    return SOFT * jax.nn.softplus(f / SOFT)


def positive(y, f, extra):
    return gaussian(y, soft(f), extra)


def rising(y, f, extra):
    slope = y >= RISES
    return jnp.where(
        slope,
        log_ndtr(f / STEEP),
        gaussian(jnp.where(slope, 0.0, y), jnp.where(slope, 0.0, f), extra),
    )


def fit(log_p, y, noise, start, slopes=False):
    """The settings (mean, log size, log reach) of all stations together. `y` is (stations, depths)."""
    places = np.r_[
        squeeze(SEEN), np.linspace(squeeze(5), squeeze(1000), STEPS) if slopes else []
    ]
    is_slope = jnp.arange(len(places)) >= len(SEEN)
    x, extra = jnp.asarray(places), jnp.log(noise)
    data = jnp.concatenate(
        [jnp.asarray(y), jnp.full((len(y), len(places) - len(SEEN)), RISES)], 1
    )

    def parts(p):
        return jnp.exp(2 * p[1]) * (
            matern(x, is_slope, x, is_slope, jnp.exp(p[2])) + 1e-7 * jnp.eye(len(x))
        ), jnp.where(is_slope, 0.0, p[0])

    def total(p):
        K, mean = parts(p)
        one = lambda row: score(
            log_p,
            K,
            mean,
            row,
            jax.lax.stop_gradient(top(log_p, K, mean, row, extra)[0]),
            extra,
        )
        return -jax.vmap(one)(data).mean()

    down = jax.jit(jax.value_and_grad(total))
    best = so.minimize(
        lambda p: [np.asarray(v, float) for v in down(jnp.asarray(p))],
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (-3, 7), (-3, 3)],
    )
    p = jnp.asarray(best.x)

    def look(row, new):
        K, mean = parts(p)
        f, _ = top(log_p, K, mean, row, extra)
        cross = jnp.exp(2 * p[1]) * matern(
            x, is_slope, new, jnp.zeros(len(new), bool), jnp.exp(p[2])
        )
        there, t = elsewhere(log_p, K, mean, row, f, extra, cross, p[0])
        return there, jnp.exp(2 * p[1]) - (t**2).sum(0)

    return (
        best.x,
        -float(best.fun),
        lambda new: tuple(
            np.asarray(v)
            for v in jax.vmap(look, (0, None))(data, jnp.asarray(squeeze(new)))
        ),
    )


def judged(truth, mean, var, noise, seen, warp=lambda f: f):
    """The best guess and a 95 % band in the unit of the reading, and the scores at the depths that nobody saw."""
    f = mean[..., None] + np.sqrt(np.maximum(var, 1e-12))[..., None] * NODES
    g = np.asarray(warp(f))
    guess = (g * WEIGHTS).sum(-1)
    spread = np.sqrt(np.maximum(var, 0))
    low, high = (
        np.asarray(warp(mean - 1.96 * spread)),
        np.asarray(warp(mean + 1.96 * spread)),
    )
    nats = np.log((norm.pdf(truth[..., None], g, noise) * WEIGHTS).sum(-1) + 1e-300)
    miss = truth - guess
    said = dict(
        rmse=float(np.sqrt((miss[:, ~seen] ** 2).mean())),
        inside=float(
            ((truth > low - 2 * noise) & (truth < high + 2 * noise))[:, ~seen].mean()
        ),
        nats=float(np.median(nats[:, ~seen].mean(1))),
    )
    return said, guess, low, high


if __name__ == "__main__":
    with np.load(HERE / "data/casts.npz") as file:
        depth, oxygen, density, place = (
            file[name].astype(float) for name in ("depth", "oxygen", "density", "place")
        )
    seen = np.isin(depth, SEEN)
    poor = oxygen.min(1) < POOR
    out, said = dict(depth=depth, seen=seen, place=place, poor=poor), {}
    jobs = dict(
        oxygen=(oxygen[poor], gaussian, [80.0, 4.4, -0.5], False, lambda f: f), oxygen_positive=(oxygen[poor], positive, [80.0, 4.4, -0.5], False, soft),
        density=(density, gaussian, [26.0, 0.2, 0.0], False, lambda f: f), density_rising=(density, rising, [26.0, 0.2, 0.0], True, lambda f: f),
    )  # fmt: skip
    for name, (truth, log_p, start, slopes, warp) in jobs.items():
        noise = NOISE[name.split("_")[0]]
        p, value, look = fit(log_p, truth[:, seen], noise, start, slopes)
        mean, var = look(depth)
        said[name], guess, low, high = judged(truth, mean, var, noise, seen, warp)
        said[name] |= dict(
            evidence=value,
            mean=float(p[0]),
            size=float(np.exp(p[1])),
            reach=float(np.exp(p[2])),
            stations=len(truth),
        )
        if name.startswith("oxygen"):
            said[name] |= dict(
                negative=float((low[:, ~seen] < 0).mean()),
                negative_stations=int((low < 0).any(1).sum()),
                negative_guess=int((guess < 0).any(1).sum()),
            )
        else:
            falls = np.diff(guess) < -0.002
            said[name] |= dict(
                falling_stations=int(falls.any(1).sum()),
                deepest_fall=float(
                    np.maximum.accumulate(guess, 1).__sub__(guess).max()
                ),
            )
        out |= {
            f"{name}_{k}": v.astype("f4")
            for k, v in dict(guess=guess, low=low, high=high).items()
        }
        print(name, {k: round(v, 4) for k, v in said[name].items()}, flush=True)
    # which of the two is closer to the hidden depths, station by station
    for name, other, truth in (
        ("oxygen", "oxygen_positive", oxygen[poor]),
        ("density", "density_rising", density),
    ):
        a, b = (
            np.sqrt(((out[f"{n}_guess"] - truth)[:, ~seen] ** 2).mean(1))
            for n in (name, other)
        )
        said[other]["better_at"] = int((b < a).sum())
        print(other, "closer at", said[other]["better_at"], "of", len(a))
    (HERE / "fits/casts.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(
        HERE / "fits/casts.npz",
        oxygen=oxygen.astype("f4"),
        density=density.astype("f4"),
        **out,
    )
