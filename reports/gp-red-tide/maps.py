"""The maps of all likelihoods from all bottles, the beach day by day, and an exact judge for them.

    pixi run dvc repro reports/gp-red-tide/dvc.yaml:maps

The judge samples p(f | y) without an approximation, for the same settings: elliptical slice sampling (Murray et al., 2010)
from Laplace's Gaussian instead of the prior. It then only has to correct what Laplace got wrong, and so mixes quickly.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from model import (
    FISH,
    HERE,
    LIKELIHOODS,
    LIMIT,
    SEED,
    answers,
    as_read,
    chance,
    elsewhere,
    flat,
    kernel,
    mode,
    negbin_below,
    newton,
    prior,
    read,
    slopes,
)
from scipy.optimize import brentq

from geobench.tutorials.runs import effective_draws
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAY = CONFIG["day"]  # the governor declared a state of emergency
NAMES = ("negbin", "censored", "ordered", "seen", "fish", "poisson")
KEEP, THIN, WARM = CONFIG["keep"], CONFIG["thin"], CONFIG["warm"]
STEP = CONFIG["step"]  # km between two places on the beach


def settings(name):
    return jnp.asarray(
        next(
            row["p"]
            for row in json.loads((HERE / "fits/settings.json").read_text())
            if row["name"] == name
        )
    )


def gauss(name, b):
    """The mode and all that a prediction needs."""
    x, y, p, log_p = (
        jnp.asarray(b.where),
        jnp.asarray(as_read(name, b)),
        settings(name),
        LIKELIHOODS[name],
    )
    f, steps = mode(log_p, p, x, y)
    return x, y, p, log_p, f, int(steps)


def even(name, p):
    """The value of f at which a bottle has an even chance of 100,000 cells per litre (`seen`: of one cell in 3 mL).

    The mean and the median of a bottle are not the same: `negbin` speaks of the mean, the others of the median.
    """
    if name == "negbin":
        return brentq(lambda f: negbin_below(299, f, np.exp(p[5])) - 0.5, 5, 25)
    return 0.0 if name in ("seen", "fish") else float(FISH)


def at(where, day):
    return jnp.asarray(
        np.column_stack([flat(where[:, 0], where[:, 1]), np.full(len(where), day)])
    )


def far_from(places, b, day):
    """Distance to the nearest bottle, in km, of those within ten days."""
    near = b.where[abs(b.where[:, 2] - day) <= 10]
    return np.sqrt(
        ((flat(places[:, 0], places[:, 1])[:, None] - near[None, :, :2]) ** 2).sum(2)
    ).min(1)


def exact(x, y, p, log_p, f, new, key):
    """Draws of f at the new places, from the exact posterior; and the same number from Laplace's Gaussian."""
    n = len(y)
    K = prior(p, x)
    _, root, s = newton(log_p, K, p[0], y, f, p[5])
    t = solve_triangular(root, s[:, None] * K, lower=True)
    spread = jnp.linalg.cholesky(K - t.T @ t + 1e-7 * jnp.exp(2 * p[1]) * jnp.eye(n))
    centre = p[0] + K @ slopes(log_p, y, f, p[5])[0]
    g, w = slopes(log_p, y, f, p[5])
    target = f + g / w  # the site of each reading: made-up value and precision
    # log p(y | f) minus the logarithm of its site: what Laplace got wrong
    wrong = lambda v: (
        jax.vmap(log_p, (0, 0, None))(y, v, p[5]) + 0.5 * w * (v - target) ** 2
    ).sum()

    def move(state, key):
        d, now = state
        a, b, c = jax.random.split(key, 3)
        other, height, turn = (
            spread @ jax.random.normal(a, (n,)),
            now + jnp.log(jax.random.uniform(b)),
            2 * jnp.pi * jax.random.uniform(c),
        )

        def shrink(s):
            low, high, turn, key, _, _ = s
            low, high = jnp.where(turn < 0, turn, low), jnp.where(turn < 0, high, turn)
            key, one = jax.random.split(key)
            turn = jax.random.uniform(one, minval=low, maxval=high)
            v = d * jnp.cos(turn) + other * jnp.sin(turn)
            return low, high, turn, key, v, wrong(centre + v)

        first = d * jnp.cos(turn) + other * jnp.sin(turn)
        *_, v, now = jax.lax.while_loop(
            lambda s: ~(s[5] > height),
            shrink,
            (turn - 2 * jnp.pi, turn, turn, c, first, wrong(centre + first)),
        )
        return (v, now), None

    def several(state, key):
        state, _ = jax.lax.scan(move, state, jax.random.split(key, THIN))
        return state, state[0]

    start, onward, last = jax.random.split(key, 3)
    state = (jnp.zeros(n), wrong(centre))
    state, _ = jax.lax.scan(move, state, jax.random.split(start, WARM))
    _, draws = jax.lax.scan(several, state, jax.random.split(onward, KEEP))
    # from the bottles to the new places: p(f_* | f)
    L = jnp.linalg.cholesky(K)
    half = solve_triangular(L, kernel(p, x, new), lower=True)
    rest = jnp.linalg.cholesky(
        kernel(p, new, new)
        - half.T @ half
        + 1e-7 * jnp.exp(2 * p[1]) * jnp.eye(len(new))
    )
    a, b = jax.random.split(last)
    there = lambda v, key: (
        p[0]
        + jax.vmap(lambda one: half.T @ solve_triangular(L, one, lower=True))(v)
        + jax.random.normal(key, (len(v), len(new))) @ rest.T
    )
    plain = jax.random.normal(b, draws.shape) @ spread.T
    return there(centre - p[0] + draws, a), there(centre - p[0] + plain, b)


if __name__ == "__main__":
    b = read()
    with np.load(HERE / "data/places.npz") as file:
        sea, beach = file["sea"], file["beach"]
    out, said = dict(beach=beach), {}
    days = np.arange(1.0, 32.0)
    keep = np.min([far_from(sea, b, day) for day in (5.0, 13.0, 21.0, 29.0)], 0) < 25
    out["sea"] = sea[keep]
    for name in NAMES:
        x, y, p, log_p, f, steps = gauss(name, b)
        look = jax.jit(
            lambda new: (lambda m, t: (m, jnp.exp(2 * p[1]) - (t**2).sum(0)))(
                *elsewhere(log_p, prior(p, x), p[0], y, f, p[5], kernel(p, x, new))
            )
        )
        frames = [look(at(out["sea"], day)) for day in days[::3]]
        out[f"{name}_mean"], out[f"{name}_var"] = (
            np.array([np.asarray(fr[k]) for fr in frames], "f4") for k in (0, 1)
        )
        strip = [look(at(beach, day)) for day in days]
        out[f"{name}_beach_mean"], out[f"{name}_beach_var"] = (
            np.array([np.asarray(fr[k]) for fr in strip], "f4") for k in (0, 1)
        )
        # the chance that a bottle there has at least 100,000 cells per litre (`seen`: at least one cell in 3 mL)
        yes = (
            chance
            if name in ("seen", "fish")
            else (lambda m, v: answers(name, p, m, v)[:, 3:].sum(1))
        )
        out[f"{name}_chance"] = np.array(
            [yes(*(np.asarray(v) for v in fr)) for fr in frames], "f4"
        )
        if name == "poisson":  # only for the picture of its error bars
            continue
        line = even(name, p)
        judge, plain = exact(x, y, p, log_p, f, at(beach, DAY), jax.random.key(SEED))
        judge, plain = np.asarray(judge), np.asarray(plain)
        km = STEP * (judge > line).sum(1), STEP * (plain > line).sum(1)
        chances = (judge > line).mean(0), (plain > line).mean(0)
        said[name] = dict(
            line=line, steps=steps, fresh=min(effective_draws(judge[:, k]) for k in range(0, len(beach), 6)), km_exact=np.quantile(km[0], [0.025, 0.5, 0.975]).tolist(), km_laplace=np.quantile(km[1], [0.025, 0.5, 0.975]).tolist(),
            mean_km=[float(k.mean()) for k in km], off=float(abs(chances[0] - chances[1]).max()), typical=float(abs(chances[0] - chances[1]).mean()), chance_exact=chances[0].round(4).tolist(), chance_laplace=chances[1].round(4).tolist(),
            mean_exact=judge.mean(0).round(3).tolist(), sd_exact=judge.std(0).round(3).tolist(), mean_laplace=out[f"{name}_beach_mean"][int(DAY) - 1].round(3).tolist(), sd_laplace=np.sqrt(out[f"{name}_beach_var"][int(DAY) - 1]).round(3).tolist(),
        )  # fmt: skip
        print(
            name,
            {
                k: v
                for k, v in said[name].items()
                if not isinstance(v, list) or len(v) < 5
            },
            flush=True,
        )
    (HERE / "fits/maps.json").write_text(
        json.dumps(
            dict(day=DAY, limit=LIMIT, beach_km=STEP * len(beach), names=said), indent=1
        )
    )
    np.savez_compressed(HERE / "fits/maps.npz", **out)
