"""The steps of the page on 4,000 readings, where the exact GP and the bound over all readings are still possible.

    pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml:explain

What a batch says about the whole bound, how fast the summary gets there with a running average and with Adam, and which
noise each score chooses. `scan` is one line of pixels through the cold wake, which the page's figures compute on.
"""

import time
from functools import partial

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyrox_gp as px
from model import (
    SEED,
    Sea,
    Summary,
    average,
    bound,
    exact_predict,
    exact_score,
    celsius,
    guess,
    kernel,
    predict,
    sparse,
    write_json,
)
from scipy.optimize import minimize
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


COUNT, PLACES = CONFIG["count"], CONFIG["places"]
SIZES = CONFIG["sizes"]
MANY = CONFIG["many"]
SCAN = CONFIG["scan"]  # night and latitude


@jax.jit
def collapsed(theta, places, x, y):
    K_zz, K_xz, k_xx = sparse(theta, places).predictive_blocks(x)
    return gi.collapsed_elbo(y, k_xx, K_xz, K_zz, jnp.exp(theta[3]) ** 2)


def best(theta, places, x, y):
    """The summary after all readings at once."""
    return average(Summary.empty(len(places)), theta, places, x, y, 1.0, len(y))


def climb_settings(score, theta):
    slope = jax.jit(jax.value_and_grad(lambda t: -score(t)))
    found = minimize(
        lambda t: [np.asarray(v, float) for v in slope(t)],
        np.asarray(theta),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=60),
    )
    return jnp.asarray(found.x), -float(found.fun)


def scan(sea):
    """Every other pixel of one hour along one latitude: km to the east and °C."""
    night, lat = SCAN
    hour = night * 7 - 7 + 3
    row = int(
        np.nanargmin(
            np.abs(
                np.nanmean(np.where(np.isfinite(sea.lat), sea.lat, np.nan), axis=1)
                - lat
            )
        )
    )
    line = sea.sst[hour, row]
    good = line > 0
    east = sea.pixel.reshape(*sea.lat.shape, 2)[row, :, 0]
    return dict(
        east=np.round(east[good], 1).tolist(),
        warm=np.round(celsius(line[good]), 2).tolist(),
    )


if __name__ == "__main__":
    sea = Sea()
    rng = np.random.default_rng([SEED, 3])
    x, y = sea.batch(rng, COUNT, True)
    level = float(y.mean())
    x, y = jnp.asarray(x), jnp.asarray(y - level)
    new = jnp.asarray(sea.batch(rng, 2000, True)[0])
    theta = guess()
    places = px.init_inducing(
        x,
        PLACES,
        kernel=kernel(theta),
        method="greedy",
        key=jax.random.key(CONFIG["seed"]),
    )
    top, exact = best(theta, places, x, y), float(exact_score(theta, x, y))
    said = dict(
        count=COUNT,
        places=PLACES,
        settings=np.exp(theta).tolist(),
        exact=exact,
        collapsed=float(collapsed(theta, places, x, y)),
        scan=scan(sea),
    )
    whole = float(bound(theta, places, top.guide(), x, y))
    said["uncollapsed_at_best"] = whole
    said["kl"] = float(top.guide().kl_divergence())
    mean, var = exact_predict(theta, x, y, new)
    m, v = predict(theta, places, top, new)
    said["map"] = dict(
        miss=float(jnp.sqrt(((m - mean) ** 2).mean())),
        bar=float(jnp.sqrt(v).mean()),
        exact_bar=float(jnp.sqrt(var).mean()),
    )
    print({k: v for k, v in said.items() if k != "scan"}, flush=True)

    # one batch as a guess of the whole bound, with and without N / B
    guide = top.guide()
    guesses = []
    for size in SIZES:
        picks = jnp.asarray(rng.integers(COUNT, size=(CONFIG["repeats"], size)))
        scaled = jax.lax.map(
            lambda i: bound(theta, places, guide, x[i], y[i], COUNT), picks
        )
        plain = jax.lax.map(lambda i: bound(theta, places, guide, x[i], y[i]), picks)
        guesses.append(
            dict(
                size=size,
                mean=float(scaled.mean()),
                sd=float(scaled.std()),
                plain=float(plain.mean()),
                sample=np.round(np.asarray(scaled[:60]), 0).tolist(),
            )
        )
    said["guesses"] = guesses

    # the way of the summary to the top, in batches of 100
    look = jax.jit(lambda guide: bound(theta, places, guide, x, y))
    ways = {}

    def follow(name, state, step, guide_of, steps=CONFIG["steps"]):
        rows, spent = [], 0.0
        for n in range(1, steps + 1):
            i = jnp.asarray(rng.integers(COUNT, size=CONFIG["batch"]))
            start = time.perf_counter()
            state = jax.block_until_ready(step(state, n, x[i], y[i]))
            spent += (time.perf_counter() - start) * (n > 1)
            if n in (
                1,
                2,
                3,
                5,
                7,
                10,
                15,
                20,
                30,
                40,
                60,
                80,
                100,
                150,
                200,
                300,
                400,
                600,
                800,
                1200,
            ):
                rows.append(dict(step=n, bound=float(look(guide_of(state)))))
        ways[name] = dict(rows=rows, per_step=spent / (steps - 1))
        print(name, rows[::4], ways[name]["per_step"], flush=True)

    follow(
        "mean",
        Summary.empty(PLACES),
        lambda s, n, a, b: average(s, theta, places, a, b, 1 / n, COUNT),
        lambda s: s.guide(),
    )
    follow(
        "running",
        Summary.empty(PLACES),
        lambda s, n, a, b: average(s, theta, places, a, b, max(0.05, 1 / n), COUNT),
        lambda s: s.guide(),
    )
    for rate in (0.003, 0.01, 0.03):
        adam = optax.adam(rate)
        of = lambda p: px.WhitenedGuide(p[0], jnp.tril(p[1]))

        @partial(jax.jit)
        def step(state, n, a, b, adam=adam):
            p, memory = state
            slope = jax.grad(
                lambda p: -bound(theta, places, of(p), a, b, COUNT) / COUNT
            )(p)
            change, memory = adam.update(slope, memory)
            return optax.apply_updates(p, change), memory

        p = (jnp.zeros(PLACES), jnp.eye(PLACES))
        follow(f"adam_{rate}", (p, adam.init(p)), step, lambda s: of(s[0]))
    said["ways"] = ways

    # which settings each score likes best
    fitted, value = climb_settings(lambda t: exact_score(t, x, y), theta)
    rows = [dict(places=COUNT, score=value, settings=np.exp(fitted).tolist())]
    for count in MANY:
        z = px.init_inducing(
            x,
            count,
            kernel=kernel(theta),
            method="greedy",
            key=jax.random.key(CONFIG["seed_main"]),
        )
        t, value = climb_settings(lambda t, z=z: collapsed(t, z, x, y), theta)
        rows.append(
            dict(
                places=count,
                score=value,
                settings=np.exp(t).tolist(),
                at_exact=float(collapsed(fitted, z, x, y)),
            )
        )
        print(rows[-1], flush=True)
    said["fitted"] = rows
    write_json("explain", said)
