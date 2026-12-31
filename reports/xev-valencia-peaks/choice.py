"""Rules that choose the line: how well a generalised Pareto law fits above each one, and what each rule then says about the storm of 100 years."""

import jax
import jax.numpy as jnp
import numpy as np
from peaks import CONFIG as SHARED, ENDS, YEARS, padded, three
from pyrox_xtreme.primitives import (
    gpd_icdf,
    gpd_log_prob,
    gpd_log_survival,
    gpd_return_level,
)
from scipy.stats import gamma

from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
DAYS = (
    int(
        (
            np.datetime64(f"{SHARED['years'][1]}-12-31")
            - np.datetime64(f"{SHARED['years'][0]}-01-01")
        ).astype(int)
    )
    + 1
)
LINES = np.array(CONFIG["lines"], float)
CELLS = [
    jnp.asarray(a.ravel())
    for a in np.meshgrid(*(np.linspace(*CONFIG["grid"][k]) for k in ("scale", "shape")))
]


@jax.jit
def _posterior(excess, there, mean):
    """The weight of every cell, whose scales are multiples of the mean excess."""
    scale, shape = CELLS[0] * mean, CELLS[1]
    prior = -0.5 * (
        (scale / SHARED["prior"]["spread"]) ** 2
        + (shape / SHARED["prior"]["shape"]) ** 2
    )

    def one(s, x):
        return jnp.where(there, gpd_log_prob(excess, s, x), 0.0).sum()

    return scale, shape, jax.nn.softmax(prior + jax.vmap(one)(scale, shape))


@jax.jit
def _level(rates, scale, shape):
    return gpd_return_level(SHARED["period"] * rates[:, None], scale, shape)


@jax.jit
def _unseen(over, there, up, scale, shape, w, many, days):
    """What the law above one line says of the storms above the highest one, each time without that storm: Σ log p, for the storms and for the days without one."""
    # the rate has the posterior Gamma(many + ½), and without one storm 1 / E[1 / rate] is many − ½
    log_p = jnp.log((many - 0.5) / days) + jax.vmap(
        lambda e: gpd_log_prob(e, scale, shape)
    )(over + up)
    each = -jax.nn.logsumexp(-log_p, axis=1, b=w)  # 1 / E[1 / p], leave one out
    quiet = jnp.log1p(-many / days * jnp.exp(gpd_log_survival(up, scale, shape)))
    return jnp.where(there, each, 0.0).sum() + (days - there.sum()) * (w @ quiet)


@jax.jit
def best_many(excess, there):
    """The most likely law of a record, by the search over θ = ξ/σ alone: for each θ the best shape is the mean of log(1 + θ e)."""
    n = there.sum()
    mean = jnp.where(there, excess, 0.0).sum() / n
    top = jnp.where(there, excess, 0.0).max()
    theta = jnp.concatenate(
        [
            -jnp.geomspace(1 - CONFIG["edge"], CONFIG["flat"], CONFIG["search"]) / top,
            jnp.geomspace(CONFIG["flat"], CONFIG["steepest"], CONFIG["search"]) / mean,
        ]
    )

    def one(t):
        shape = jnp.where(there, jnp.log1p(t * excess), 0.0).sum() / n
        return shape, -n * (jnp.log(shape / t) + shape + 1)

    shape, score = jax.vmap(one)(theta)
    i = jnp.argmax(jnp.where(shape > CONFIG["lowest_shape"], score, -jnp.inf))
    return shape[i] / theta[i], shape[i]


@jax.jit
def misfit(excess, there, scale, shape):
    """Anderson and Darling's A²: how far the storms are from a law, with the tails counted most."""
    n = there.sum()
    e = jnp.sort(jnp.where(there, excess, jnp.inf))
    ls = gpd_log_survival(jnp.where(jnp.isfinite(e), e, 0.0), scale, shape)
    lc = jnp.log(-jnp.expm1(jnp.minimum(ls, -1e-12)))
    i = jnp.arange(len(e))
    back = jnp.where(i < n, ls[jnp.clip(n - 1 - i, 0)], 0.0)
    return -n - jnp.where(i < n, (2 * i + 1) * (lc + back), 0.0).sum() / n


def levels(law, many):
    """The storm of 100 years in every cell, over the line, for a few equally likely yearly numbers, with the weights."""
    k = (np.arange(CONFIG["rates"]) + 0.5) / CONFIG["rates"]
    a_year = gamma.ppf(k, many + 0.5) / YEARS
    z = np.asarray(_level(jnp.asarray(a_year), *law[:2]))
    return z.ravel(), np.tile(np.asarray(law[2]) / len(k), len(k))


def quantiles(parts):
    """The median and the two ends of a mixture: (values, weights, share) for each part."""
    z = np.concatenate([p[0] for p in parts])
    w = np.concatenate([p[1] * p[2] for p in parts])
    return weighted_quantiles(z, w, ENDS).tolist()


def ask(lists, table):
    """Every line and every rule on one record.

    `lists` has the peaks of the storms above each line, and `table` how large the misfit can be by chance. Returns the storm of 100 years for each line and each rule, the shape at each line, and what each rule chose."""
    top = lists[-1] - LINES[-1]
    over, there_top = padded(top)
    rows, seen, laws = [], [], []
    for u, peaks in zip(LINES, lists, strict=True):
        excess, there = padded(peaks - u)
        many = len(peaks)
        law = _posterior(excess, there, (peaks - u).mean())
        z, w = levels(law, many)
        scale, shape = best_many(excess, there)
        far = float(misfit(excess, there, scale, shape))
        allowed = float(np.interp(shape, table["shapes"], table["ends"]))
        seen.append(
            float(
                _unseen(
                    over,
                    there_top,
                    LINES[-1] - u,
                    *law,
                    many,
                    DAYS,
                )
            )
        )
        laws.append((z + u, w))
        rows.append(
            dict(
                many=many,
                level=quantiles([(z + u, w, 1.0)]),
                shape=three(law[1], law[2]),
                best=[float(scale), float(shape)],
                misfit=far,
                fits=far <= allowed,
            )
        )
    weight = np.exp(np.array(seen) - max(seen))
    weight /= weight.sum()
    fits = np.array([r["fits"] for r in rows])
    shapes = np.array([r["shape"] for r in rows])
    # the lowest line that fits, and so do all lines above it
    good = [i for i in range(len(rows)) if fits[i:].all()] or [len(rows) - 1]
    # the lowest line whose shape is inside the range of every line above it
    calm = [
        i
        for i in range(len(rows))
        if ((shapes[i:, 1] <= shapes[i, 0]) & (shapes[i, 0] <= shapes[i:, 2])).all()
    ]
    chosen = dict(fit=good[0], calm=calm[0], unseen=int(np.argmax(weight)))
    told = {name: rows[i]["level"] for name, i in chosen.items()}
    told["vote"] = quantiles([(*law, p) for law, p in zip(laws, weight, strict=True)])
    return dict(rows=rows, weight=weight.tolist(), chosen=chosen, told=told)


def chance_of_misfit(shape, seed):
    """How large the misfit gets by chance when the law is right, with the law fitted each time: its end, by the shape."""
    rng, asked = np.random.default_rng([CONFIG["seed"], seed]), CONFIG["misfit"]
    out = []
    for _ in range(asked["records"]):
        e, there = padded(
            np.asarray(gpd_icdf(rng.uniform(size=asked["storms"]), 1.0, shape))
        )
        out.append(float(misfit(e, there, *best_many(e, there))))
    return dict(shape=shape, end=float(np.quantile(out, asked["below"])))
