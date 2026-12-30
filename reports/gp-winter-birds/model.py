"""Two records, one prior, two likelihoods, and every way to a Gaussian that the page talks about.

The birds: `f` is the logarithm of the number of birds per km², and `known` the km² that a transect watched.
The water: `f` is the temperature in °C, and `known` isn't used.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.special import gammaln

from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
SEED = CONFIG["seed"]
DEGREE = 111.2  # km
CENTRE = CONFIG["centre"]  # of the flat map
JITTER = CONFIG["jitter"]  # on the diagonal of the prior, a constant
FLOOR = CONFIG[
    "floor"
]  # the smallest precision of a site where only positive ones are allowed
NU = CONFIG["nu"]  # degrees of freedom of the thermometers' noise
CRUISE, BIRD = CONFIG["cruise"], "fulmar"
KINDS = (
    "fulmar",
    "kittiwake",
    "gannet",
    "shearwater",
    "storm_petrel",
    "herring_gull",
    "black_backed_gull",
    "dovekie",
)
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


class Data(NamedTuple):
    where: np.ndarray  # (N, 3): km east, km north, day
    y: np.ndarray  # (N,), birds or °C
    known: np.ndarray  # (N,), km² watched, or zeros


def flat(lat, lon):
    """Degrees to km east and km north of the middle of the map."""
    return local_map(lat, lon, CENTRE)


def birds(cruise=CRUISE, kind=BIRD):
    """The transects of one cruise in their order. Day 0 is its first day."""
    with np.load(HERE / "data/transects.npz") as file:
        mine = file["cruise"] == cruise
        where = np.column_stack(
            [
                flat(file["lat"][mine], file["lon"][mine]),
                file["day"][mine] - file["day"][mine].min(),
            ]
        )
        return Data(where, file[kind][mine].astype(float), file["area"][mine])


def water():
    """(ships, casts, buoys), January 1984. Day 0 is 1 January, 0 UTC."""
    with np.load(HERE / "data/water.npz") as file:
        where = np.column_stack([flat(file["lat"], file["lon"]), file["day"] - 1])
        return tuple(
            Data(
                where[file["who"] == k],
                file["temperature"][file["who"] == k],
                np.zeros((file["who"] == k).sum()),
            )
            for k in range(3)
        )


# ---- the prior: a constant and a Matérn-3/2. p = (mean, log size, log reach in km, log reach in days, extra)
def kernel(p, a, b):
    reach = jnp.exp(jnp.array([p[2], p[2], p[3]]))
    a, b = a / reach, b / reach
    r = jnp.sqrt(
        3
        * jnp.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 1e-14)
    )
    return jnp.exp(2 * p[1]) * (1 + r) * jnp.exp(-r)


def prior(p, x):
    return kernel(p, x, x) + JITTER * jnp.eye(len(x))


# ---- the likelihood of one reading, its slope g, and the precision λ that a method gives to its site
def bird_log(y, f, known, extra):
    """Negative binomial: a Poisson count whose rate differs from transect to transect, variance μ + μ²/α."""
    alpha, rate = jnp.exp(extra), f + jnp.log(known)
    both = jnp.logaddexp(extra, rate)
    return (
        gammaln(y + alpha)
        - gammaln(alpha)
        - gammaln(y + 1)
        + alpha * (extra - both)
        + y * (rate - both)
    )


def bird_slopes(y, f, known, extra, how="true"):
    alpha, mu = jnp.exp(extra), known * jnp.exp(f)
    share = alpha / (alpha + mu)
    # true: −d²log p / df². fisher: its mean over all readings that this f could give
    return share * (y - mu), share * mu if how == "fisher" else (
        y + alpha
    ) * share * mu / (alpha + mu)


def water_log(y, f, known, extra):
    """Student-t noise with the scale exp(extra)."""
    z = (y - f) / jnp.exp(extra)
    return (
        gammaln((NU + 1) / 2)
        - gammaln(NU / 2)
        - 0.5 * jnp.log(NU * jnp.pi)
        - extra
        - (NU + 1) / 2 * jnp.log1p(z**2 / NU)
    )


def water_slopes(y, f, known, extra, how="true"):
    square, r = jnp.exp(2 * extra), y - f
    under = NU * square + r**2
    if how == "true":  # negative for |r| > √ν σ
        lam = (NU + 1) * (NU * square - r**2) / under**2
    elif how == "gauss":  # Gauss-Newton: without the bend of the logarithm
        lam = (NU + 1) / under
    else:  # fisher: the same for all readings
        lam = (NU + 1) / ((NU + 3) * square) * jnp.ones_like(r)
    return (NU + 1) * r / under, lam


class Likelihood(NamedTuple):
    log: callable
    slopes: callable


BIRDS, WATER = Likelihood(bird_log, bird_slopes), Likelihood(water_log, water_slopes)


# ---- regression on sites with positive precisions, and the way to the mode
def regression(K, mean, nat, lam):
    """The weights a with f = mean + K a, for sites with precision `lam` and information `nat` = λ ỹ."""
    s = jnp.sqrt(lam)
    root = jnp.linalg.cholesky(jnp.eye(len(s)) + s[:, None] * K * s)
    b = nat - lam * mean
    return b - s * cho_solve((root, True), s * (K @ b)), root, s


def height(lik, a, f, mean, data, extra):
    """log p(y | f) + log p(f) up to a constant, with f = mean + K a."""
    return lik.log(data.y, f, data.known, extra).sum() - 0.5 * a @ (f - mean)


def target(lik, K, mean, f, data, extra, how):
    """The weights after one full step from `f`."""
    g, lam = lik.slopes(data.y, f, data.known, extra, how)
    lam = jnp.maximum(lam, FLOOR)
    return regression(K, mean, lam * f + g, lam)[0]


@partial(jax.jit, static_argnames=("lik", "how"))
def one_step(lik, K, mean, a, f, data, extra, rate, how):
    new = target(lik, K, mean, f, data, extra, how)
    a = a + rate * (new - a)
    return a, mean + K @ a


def walk(
    lik, K, mean, data, extra, rate=1.0, how="true", most=100, tol=1e-6, start=None
):
    """Steps of one fixed length. The height and the largest move after each, and where it ended."""
    a = jnp.zeros(len(data.y)) if start is None else start
    f = mean + K @ a
    path = [(float(height(lik, a, f, mean, data, extra)), 0.0)]
    for _ in range(most):
        a, new = one_step(lik, K, mean, a, f, data, extra, rate, how)
        path.append(
            (float(height(lik, a, new, mean, data, extra)), float(abs(new - f).max()))
        )
        f = new
        if not np.isfinite(path[-1]).all() or path[-1][1] < tol:
            break
    return np.array(path), a, f


@partial(jax.jit, static_argnames=("lik", "how"))
def top(lik, K, mean, data, extra, how="true", start=None):
    """The mode: a full step, halved until it climbs. Returns the weights a, f, the steps, and the trials."""
    halves = 0.5 ** jnp.arange(20)

    def go(state):
        a, f, now, _, k, trials = state
        d = target(lik, K, mean, f, data, extra, how) - a
        Kd = K @ d
        tried = jax.vmap(
            lambda s: height(lik, a + s * d, f + s * Kd, mean, data, extra)
        )(halves)
        up = tried > now
        first = jnp.argmax(up)
        s = jnp.where(up.any(), halves[first], 0.0)
        return (
            a + s * d,
            f + s * Kd,
            jnp.where(up.any(), tried[first], now),
            abs(s * Kd).max(),
            k + 1,
            trials + first,
        )

    a = jnp.zeros(len(data.y)) if start is None else start
    f = mean + K @ a
    a, f, _, _, k, trials = jax.lax.while_loop(
        lambda s: (s[3] > 1e-8) & (s[4] < 500),
        go,
        (a, f, height(lik, a, f, mean, data, extra), jnp.inf, 0, 0),
    )
    return a, f, k, trials


# ---- Laplace: the true curvature at the mode, which may be negative, so with a general factor of I + K Λ
def score(lik, K, mean, f, data, extra):
    """Laplace's log p(y) at the mode. The last Newton step carries the gradient of the mode in the settings."""
    f = jax.lax.stop_gradient(f)
    g, lam = lik.slopes(data.y, f, data.known, extra)
    a = jnp.linalg.solve(jnp.eye(len(f)) + lam[:, None] * K, g + lam * (f - mean))
    f = mean + K @ a
    lam = lik.slopes(data.y, f, data.known, extra)[1]
    return (
        height(lik, a, f, mean, data, extra)
        - 0.5 * jnp.linalg.slogdet(jnp.eye(len(f)) + K * lam)[1]
    )


@partial(jax.jit, static_argnames="lik")
def spread(lik, K, f, data, extra):
    """The covariance of Laplace's Gaussian, (K⁻¹ + Λ)⁻¹."""
    lam = lik.slopes(data.y, f, data.known, extra)[1]
    S = jnp.linalg.solve(jnp.eye(len(f)) + K * lam, K)
    return (S + S.T) / 2


mode = jax.jit(
    lambda lik, p, x, data: top(
        lik, prior(p, x), p[0], data, p[4], "true" if lik is BIRDS else "gauss"
    ),
    static_argnums=0,
)
evidence = jax.jit(
    lambda lik, p, x, data, f: score(lik, prior(p, x), p[0], f, data, p[4]),
    static_argnums=0,
)
grad_evidence = jax.jit(
    jax.value_and_grad(
        lambda p, lik, x, data, f: score(lik, prior(p, x), p[0], f, data, p[4])
    ),
    static_argnums=1,
)


START = {
    BIRDS: np.array(
        [
            CONFIG["start_birds"][0],
            *np.log(CONFIG["start_birds"][1:4]),
            CONFIG["start_birds"][4],
        ]
    ),
    WATER: np.array(
        [
            *CONFIG["start_water"][:2],
            *np.log(CONFIG["start_water"][2:4]),
            CONFIG["start_water"][4],
        ]
    ),
}
BOX = [
    tuple(np.log(ends)) if i in (2, 3) else ends for i, ends in enumerate(CONFIG["box"])
]


def climb(lik, data, start=None, steps=80):
    """The settings with the highest Laplace evidence, that evidence, and the mode."""
    data = jax.tree.map(jnp.asarray, data)
    x = data.where

    def down(p):
        p = jnp.asarray(p)
        value, slope = grad_evidence(p, lik, x, data, mode(lik, p, x, data)[1])
        ok = np.isfinite(value) and np.isfinite(slope).all()
        return (-float(value), -np.asarray(slope)) if ok else (1e8, np.zeros(5))

    best = so.minimize(
        down,
        START[lik] if start is None else start,
        jac=True,
        method="L-BFGS-B",
        bounds=BOX,
        options=dict(maxiter=steps, ftol=1e-11),
    )
    p = jnp.asarray(best.x)
    return p, -float(best.fun), mode(lik, p, x, data)[1]


# ---- sites from averages over a cavity: posterior linearisation, and expectation propagation for comparison
@partial(jax.jit, static_argnames=("lik", "ep"))
def smooth(lik, K, mean, data, extra, ep=False, rate=0.5, most=500, tol=1e-8):
    """The sites (information, precision), the mean and variance of q(f), its covariance, and the rounds."""
    n = len(data.y)
    every = lambda what: jax.vmap(lambda y, f, k: what(y, f, k, extra))

    def solved(nat, lam):
        a, root, s = regression(K, mean, nat, lam)
        t = solve_triangular(root, s[:, None] * K, lower=True)
        return mean + K @ a, K - t.T @ t

    def go(state):
        nat, lam, _, k = state
        m, S = solved(nat, lam)
        v = jnp.diag(S)
        without = 1 / (1 / v - lam)
        middle = without * (m / v - nat)
        f = middle[:, None] + jnp.sqrt(without)[:, None] * NODES
        if ep:
            share = jax.nn.softmax(
                every(lik.log)(data.y, f, data.known) + jnp.log(WEIGHTS), 1
            )
            mt = (share * f).sum(1)
            vt = (share * (f - mt[:, None]) ** 2).sum(1)
            lam_new, nat_new = 1 / vt - 1 / without, mt / vt - middle / without
            nat_new = jnp.where(lam_new > FLOOR, nat_new, 0.0)
        else:
            g, h = every(lik.slopes)(data.y, f, data.known)
            lam_new = jnp.maximum(h @ WEIGHTS, FLOOR)
            nat_new = g @ WEIGHTS + lam_new * middle
        lam_new = jnp.maximum(lam_new, FLOOR)
        a, b = nat + rate * (nat_new - nat), lam + rate * (lam_new - lam)
        return a, b, jnp.maximum(abs(a - nat).max(), abs(b - lam).max()), k + 1

    nat, lam, _, k = jax.lax.while_loop(
        lambda s: (s[2] > tol) & (s[3] < most),
        go,
        (jnp.zeros(n), jnp.full(n, FLOOR), jnp.inf, 0),
    )
    m, S = solved(nat, lam)
    return nat, lam, m, S, k


# ---- the exact answer for the birds
@partial(jax.jit, static_argnames=("lik", "keep", "thin", "warm"))
def exact(lik, key, f, S, data, extra, keep=4000, thin=20, warm=4000):
    """Draws of p(f | y): elliptical slice sampling (Murray et al., 2010) from Laplace's Gaussian N(f, S) instead of the prior."""
    n = len(f)
    root = jnp.linalg.cholesky(S + 1e-9 * jnp.eye(n))
    g, lam = lik.slopes(data.y, f, data.known, extra)
    # log p(y | f) minus the logarithm of its site: what Laplace got wrong
    wrong = lambda v: (
        lik.log(data.y, v, data.known, extra) - g * (v - f) + 0.5 * lam * (v - f) ** 2
    ).sum()

    def move(state, key):
        d, now = state
        a, b, c = jax.random.split(key, 3)
        other, line, turn = (
            root @ jax.random.normal(a, (n,)),
            now + jnp.log(jax.random.uniform(b)),
            2 * jnp.pi * jax.random.uniform(c),
        )

        def shrink(s):
            low, high, turn, key, _, _ = s
            low, high = jnp.where(turn < 0, turn, low), jnp.where(turn < 0, high, turn)
            key, one = jax.random.split(key)
            turn = jax.random.uniform(one, minval=low, maxval=high)
            v = d * jnp.cos(turn) + other * jnp.sin(turn)
            return low, high, turn, key, v, wrong(f + v)

        first = d * jnp.cos(turn) + other * jnp.sin(turn)
        *_, v, now = jax.lax.while_loop(
            lambda s: ~(s[5] > line),
            shrink,
            (turn - 2 * jnp.pi, turn, turn, c, first, wrong(f + first)),
        )
        return (v, now), None

    def several(state, key):
        state, _ = jax.lax.scan(move, state, jax.random.split(key, thin))
        return state, f + state[0]

    begin, onward = jax.random.split(key)
    state, _ = jax.lax.scan(
        move, (jnp.zeros(n), wrong(f)), jax.random.split(begin, warm)
    )
    return jax.lax.scan(several, state, jax.random.split(onward, keep))[1]


def named(p):
    return dict(
        zip(
            ("mean", "size", "km", "days", "extra"),
            [round(float(p[0]), 3), *np.exp(np.asarray(p)[1:]).round(4).tolist()],
            strict=True,
        )
    )
