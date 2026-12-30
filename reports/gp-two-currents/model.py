"""The profiles, and Gaussian processes whose kernel sees them through some function z = g(x).

    T(x) = m + f(g(x)) + ε,   f ~ GP(0, v k),   ε ~ N(0, v r),   k a Matérn-5/2 with reach one in z

Four choices for g: `plain` stretches all seven inputs, `picked` stretches sea level and place only, `free` is a network
that ends in two numbers, and `held` is the plain stretch followed by three small steps z + h(z), each of which may
change a distance by at most a share c. With c = 0 it is `plain`. The mean m and the size v have their best values in
closed form, so only g and the share of noise r are searched for.
"""

import csv
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
INPUTS = (
    "longitude",
    "latitude",
    "sea level",
    "sea floor",
    "season, cosine",
    "season, sine",
    "year",
)
PICKED = CONFIG["picked"]  # sea level and the place
HIDDEN_FLOATS, CHOOSING_FLOATS, SPLIT_SEED = (
    CONFIG["hidden_floats"],
    CONFIG["choosing_floats"],
    CONFIG["split_seed"],
)  # whole floats: the test, and the ones that choose a setting
WIDTHS = CONFIG["widths"]  # the free network
STEPS_OF, INSIDE = (
    CONFIG["steps_of"],
    CONFIG["inside"],
)  # the held one: three steps, each through 32 numbers
JITTER = CONFIG["jitter"]  # r is never smaller: the noise is at least 1 % of the size
KNOWN_NOISE = CONFIG[
    "known_noise"
]  # °C, when we say it: what the plain model finds with 500 to 2,000 profiles
ROUNDS, FEW, RATE, SLOW = (
    CONFIG["rounds"],
    CONFIG["few"],
    CONFIG["rate"],
    CONFIG["slow"],
)  # of Adam: rounds with and without a network, the step for the settings, and for the weights


# ---- the data
def profiles():
    with open(HERE / "data/profiles.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    v = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    names = np.random.default_rng(SPLIT_SEED).permutation(np.unique(v["float"]))
    hidden, choosing = (
        np.isin(v["float"], part)
        for part in (
            names[:HIDDEN_FLOATS],
            names[HIDDEN_FLOATS : HIDDEN_FLOATS + CHOOSING_FLOATS],
        )
    )
    return v | dict(
        raw=inputs(v["lon"], v["lat"], v["level"], v["floor"], v["day"]),
        hidden=hidden,
        choosing=choosing,
        open=~hidden & ~choosing,
    )


def inputs(lon, lat, level, floor, day):
    """The seven raw inputs, (N, 7): degrees, m, km, and the day as a season and a year since 1950."""
    year = day / 365.25
    return np.stack(
        np.broadcast_arrays(
            lon,
            lat,
            level,
            floor / 1000,
            np.cos(2 * np.pi * year),
            np.sin(2 * np.pi * year),
            year,
        ),
        -1,
    )


class Units:
    """Inputs and temperatures with mean zero and variance one over the profiles that a fit may see."""

    def __init__(self, d):
        raw, celsius = d["raw"][d["open"]], d["celsius"][d["open"]]
        self.low, self.wide, self.mean, self.sd = (
            raw.mean(0),
            raw.std(0),
            celsius.mean(),
            celsius.std(),
        )

    def x(self, raw):
        return (raw - self.low) / self.wide

    def y(self, celsius):
        return (celsius - self.mean) / self.sd


def draw(d, n, seed, also=True):
    """`n` of the profiles that a fit may see. A larger n holds the smaller one."""
    return np.random.default_rng(CONFIG["seed_draw"] + seed).permutation(
        np.flatnonzero(d["open"] & also)
    )[:n]


# ---- the functions g
def start(kind, seed=CONFIG["seed"], plain=None):
    p = dict(
        stretch=jnp.full(len(PICKED) if kind == "picked" else 7, -1.0),
        share=jnp.log(0.4),
    )
    keys = jax.random.split(jax.random.key(seed), 8)
    if kind == "free":
        del p["stretch"]
        p["net"] = [
            (jax.random.normal(k, (b, a)) / np.sqrt(a), jnp.zeros(b))
            for k, a, b in zip(keys, WIDTHS, WIDTHS[1:])
        ]
    if kind == "held":
        p |= {k: jnp.asarray(v) for k, v in plain.items()}
        p["net"] = [
            (
                jax.random.normal(k, (INSIDE, 7)) / np.sqrt(7),
                jnp.zeros(INSIDE),
                jnp.zeros((7, INSIDE)),
            )
            for k in keys[:STEPS_OF]
        ]
    return p


def at_most(W, c):
    """W, or the longest multiple of it that stretches no vector by more than c."""
    return W * jnp.minimum(1.0, c / jnp.maximum(jnp.linalg.norm(W, ord=2), 1e-12))


def seen_through(kind, p, x, c=0.0):
    """z = g(x), (N, 7) → (N, Q)."""
    if kind == "picked":
        return x[:, jnp.array(PICKED)] * jnp.exp(p["stretch"])
    if kind == "plain":
        return x * jnp.exp(p["stretch"])
    if kind == "free":
        for W, b in p["net"][:-1]:
            x = jax.nn.relu(x @ W.T + b)
        W, b = p["net"][-1]
        return x @ W.T + b
    z = x * jnp.exp(p["stretch"])
    for W, b, V in p["net"]:
        z = z + jax.nn.relu(z @ at_most(W, 1.0).T + b) @ at_most(V, c).T
    return z


# ---- the Gaussian process on z
def matern(z, w):
    d2 = jnp.maximum((z**2).sum(1)[:, None] + (w**2).sum(1) - 2 * z @ w.T, 0.0)
    d = jnp.sqrt(5 * d2 + 1e-12)
    return (1 + d + d * d / 3) * jnp.exp(-d)


def share(p):
    return jnp.exp(2 * p["share"]) + JITTER


def size_of(p, quadratic, count, noise):
    """v: its best value, or the one that belongs to a noise that we know."""
    return quadratic / count if noise is None else noise**2 / share(p)


def fitted(p, kind, x, y, c, noise):
    """The factor of C = K + r I, the best mean, the weights C⁻¹ (y − m) and the size v."""
    L = jnp.linalg.cholesky(
        matern(z := seen_through(kind, p, x, c), z) + share(p) * jnp.eye(len(y))
    )
    half = jax.scipy.linalg.solve_triangular(
        L, jnp.stack([y, jnp.ones(len(y))], 1), lower=True
    )
    m = half[:, 0] @ half[:, 1] / (half[:, 1] @ half[:, 1])
    left = half[:, 0] - m * half[:, 1]
    return L, z, m, left, size_of(p, left @ left, len(y), noise)


@partial(jax.jit, static_argnames="kind")
def evidence(p, kind, x, y, c=0.0, noise=None):
    """log p(y) in its two parts: how well the readings fit, and the volume."""
    L, _, _, left, v = fitted(p, kind, x, y, c, noise)
    return -0.5 * left @ left / v, -jnp.log(jnp.diag(L)).sum() - 0.5 * len(y) * jnp.log(
        2 * jnp.pi * v
    )


def value_and_slope(p, kind, x, y, c, noise):
    """−log p(y) and its gradient, by d log p = ½ tr((α αᵀ / v − C⁻¹) dC): one factor, one inverse, one backward pass through g."""

    def covariance(q):
        z = seen_through(kind, q, x, c)
        return matern(z, z) + share(q) * jnp.eye(len(y))

    C, back = jax.vjp(covariance, p)
    L = jnp.linalg.cholesky(C)
    inverse = jax.scipy.linalg.cho_solve((L, True), jnp.eye(len(y)))
    total = inverse.sum(1)
    alpha = inverse @ y - total * (total @ y) / total.sum()
    quadratic = y @ alpha
    v, of_share = jax.value_and_grad(lambda q: size_of(q, quadratic, len(y), noise))(p)
    value = (
        0.5 * (quadratic / v + len(y) * jnp.log(2 * jnp.pi * v))
        + jnp.log(jnp.diag(L)).sum()
    )
    extra = 0.5 * (len(y) / v - quadratic / v**2)  # zero where v has its best value
    return value, jax.tree.map(
        lambda a, b: a + extra * b,
        back(0.5 * (inverse - jnp.outer(alpha, alpha) / v))[0],
        of_share,
    )


def adam(value_and_grad, p, rounds, keep=1):
    """Adam, with a step that shrinks to zero over the second half. Also gives p after every `rounds // keep` rounds."""
    zero, rate = (
        jax.tree.map(jnp.zeros_like, p),
        {
            k: jax.tree.map(lambda _, r=SLOW if k == "net" else RATE: r, v)
            for k, v in p.items()
        },
    )

    def one(state, i):
        p, m, s = state
        value, g = value_and_grad(p)
        m, s = (
            jax.tree.map(lambda a, b, u=u, q=q: u * a + (1 - u) * b**q, t, g)
            for t, u, q in ((m, 0.9, 1), (s, 0.999, 2))
        )
        slower = jnp.minimum(1.0, 2 * (1 - i / rounds))
        p = jax.tree.map(
            lambda a, b, d, r: (
                a
                - r
                * slower
                * (b / (1 - 0.9 ** (i + 1)))
                / (jnp.sqrt(d / (1 - 0.999 ** (i + 1))) + 1e-8)
            ),
            p,
            m,
            s,
            rate,
        )
        return (p, m, s), value

    def stretch(state, block):
        state, values = jax.lax.scan(one, state, block)
        return state, (values[0], state[0])

    (p, _, _), (values, path) = jax.lax.scan(
        stretch, (p, zero, zero), jnp.arange(rounds).reshape(keep, -1)
    )
    return p, values, path


@partial(jax.jit, static_argnames=("kind", "rounds", "keep"))
def fit(p, kind, x, y, c=0.0, noise=None, rounds=ROUNDS, keep=1):
    return adam(lambda q: value_and_slope(q, kind, x, y, c, noise), p, rounds, keep)


@partial(jax.jit, static_argnames="kind")
def predict(p, kind, x, y, new, c=0.0, noise=None):
    """Mean and variance of new readings."""
    L, z, m, left, v = fitted(p, kind, x, y, c, noise)
    half = jax.scipy.linalg.solve_triangular(
        L, matern(z, seen_through(kind, p, new, c)), lower=True
    )
    return m + half.T @ left, v * (1 - (half**2).sum(0) + share(p))


# ---- the last layer as a regression on random waves: N M² and not N³
def waves(count, size, seed=CONFIG["seed_waves"]):
    """Frequencies of a Matérn-5/2 with reach one (a Student-t with five degrees of freedom) and phases."""
    rng = np.random.default_rng(seed)
    return jnp.asarray(
        rng.normal(size=(count, size)) / np.sqrt(rng.chisquare(5, (count, 1)) / 5)
    ), jnp.asarray(rng.uniform(0, 2 * np.pi, count))


def features(z, w):
    """φ(z), (N, M), with φ(z) · φ(z') ≈ k(z, z')."""
    return jnp.sqrt(2 / len(w[1])) * jnp.cos(z @ w[0].T + w[1])


def regression(p, kind, x, y, w, c, noise):
    """y = m + Φ u + ε with u ~ N(0, v I): the factor of B = I + Φᵀ Φ / r, the mean weights, m and v."""
    F, r = features(seen_through(kind, p, x, c), w), share(p)
    L = jnp.linalg.cholesky(jnp.eye(F.shape[1]) + F.T @ F / r)
    both = jnp.stack([y, jnp.ones(len(y))], 1)
    u = jax.scipy.linalg.cho_solve((L, True), F.T @ both / r)
    inner = (
        both.T @ both - (F.T @ both).T @ u
    ) / r  # the four products of y and 1 with C⁻¹ between them
    m = inner[0, 1] / inner[1, 1]
    quadratic = inner[0, 0] - m * inner[0, 1]
    return L, u[:, 0] - m * u[:, 1], m, quadratic, size_of(p, quadratic, len(y), noise)


def evidence_of_waves(p, kind, x, y, w, c=0.0, noise=None):
    L, _, _, quadratic, v = regression(p, kind, x, y, w, c, noise)
    return (
        -0.5 * quadratic / v
        - jnp.log(jnp.diag(L)).sum()
        - 0.5 * len(y) * jnp.log(2 * jnp.pi * v * share(p))
    )


@partial(jax.jit, static_argnames=("kind", "rounds", "keep"))
def fit_waves(p, kind, x, y, w, c=0.0, noise=None, rounds=ROUNDS, keep=1):
    return adam(
        jax.value_and_grad(lambda q: -evidence_of_waves(q, kind, x, y, w, c, noise)),
        p,
        rounds,
        keep,
    )


@partial(jax.jit, static_argnames="kind")
def predict_waves(p, kind, x, y, new, w, c=0.0, noise=None):
    L, u, m, _, v = regression(p, kind, x, y, w, c, noise)
    G = features(seen_through(kind, p, new, c), w)
    return m + G @ u, v * (
        (jax.scipy.linalg.solve_triangular(L, G.T, lower=True) ** 2).sum(0) + share(p)
    )


# ---- scores
def nats_each(mean, variance, y, sd):
    """log p of each reading, with the temperature in °C."""
    return -0.5 * ((y - mean) ** 2 / variance + np.log(2 * np.pi * variance)) - np.log(
        sd
    )


def score(mean, variance, y, sd):
    """Nats per reading, typical error in °C, share inside of the 95 % band, and the middle error bar in °C."""
    mean, variance = np.asarray(mean), np.asarray(variance)
    e = np.abs(y - mean)
    return dict(
        nats=float(nats_each(mean, variance, y, sd).mean()),
        error=float(sd * np.sqrt(np.mean(e**2))),
        inside=float(np.mean(e < 1.96 * np.sqrt(variance))),
        bar=float(sd * np.sqrt(np.median(variance))),
    )


def summary(p, kind, x, y, sd, c=0.0, noise=None):
    """The evidence per reading in its two parts, in nats with the temperature in °C, and the noise in °C."""
    fits, volume = (float(v) / len(y) for v in evidence(p, kind, x, y, c, noise))
    v = float(fitted(p, kind, x, y, c, noise)[-1])
    return dict(
        evidence=fits + volume - np.log(sd),
        fits=fits,
        volume=volume - np.log(sd),
        noise=float(sd * np.sqrt(v * share(p))),
        size=float(sd * np.sqrt(v)),
    )
