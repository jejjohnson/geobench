"""How far one could see from the airports of the north-east, as a GP whose readings are intervals, and every way to its posterior that the page talks about.

`f` is the natural logarithm of the visibility in miles. A report only says that the visibility was between two limits.
"""

from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import log_ndtr

from geobench.tutorials.globe import local_map
from geobench.tutorials.runs import effective_draws
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
SEED = CONFIG["seed"]
CENTRE = CONFIG["centre"]  # of the flat map
JITTER = CONFIG["jitter"]  # on the diagonal of the prior, a constant
OPEN = CONFIG["open"]  # stands for no limit
LOG_ROOT = 0.5 * np.log(2 * np.pi)


class Data(NamedTuple):
    where: np.ndarray  # (N, 2): km east, km north
    low: np.ndarray  # (N,), the logarithm of the lower limit, or -inf
    high: np.ndarray  # (N,), the logarithm of the upper limit, or inf


def flat(lat, lon):
    """Degrees to km east and km north of the middle of the map."""
    return local_map(lat, lon, CENTRE)


# the numbers that a report can hold, in miles. Old sensors know no 6, 8 and 9
FINE = np.array(CONFIG["fine"])
COARSE = FINE[~np.isin(FINE, (6, 8, 9))]
SUMMIT = CONFIG[
    "summit"
]  # Mount Washington stands in the clouds, 1900 m above its neighbours


class Reports(NamedTuple):
    name: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    miles: np.ndarray  # the number in the report
    low: np.ndarray  # the limits that it stands for, in miles
    high: np.ndarray


def limits(miles, less, top, coarse):
    """The two limits that a number stands for: halfway to the next number of its scale, and no upper one at the top of the sensor."""
    scale = COARSE if coarse else FINE
    k = int(np.argmin(abs(scale - miles)))
    low, high = (
        (scale[max(k - 1, 0)] + scale[k]) / 2,
        (scale[k] + scale[min(k + 1, len(scale) - 1)]) / 2,
    )
    return (
        (0.0, miles) if less else (low if k else 0.0, np.inf if miles == top else high)
    )


def reports(hour):
    """The last report of each station in the hour before `hour`, counted from 5 June 0 UTC."""
    with np.load(HERE / "data/reports.npz") as file:
        d = {k: file[k] for k in file.files}
    rows = []
    for i, name in enumerate(d["name"]):
        mine = d["station"] == i
        now = np.flatnonzero(mine & (d["hour"] > hour - 1) & (d["hour"] <= hour))
        if name == SUMMIT or not len(now):
            continue
        k = now[np.argmax(d["hour"][now])]
        coarse = name[0] == "K" and not np.isin(d["miles"][mine], (6, 8, 9)).any()
        # where the sensor stops: 10 miles in the USA, 9 for an automatic station in Canada, and 15 for its observers
        top = (
            10
            if name[0] == "K" and d["miles"][mine].max() <= 10
            else 9
            if d["alone"][k]
            else 15
        )
        rows.append(
            (
                name,
                d["lat"][i],
                d["lon"][i],
                d["miles"][k],
                *limits(d["miles"][k], d["less"][k], top, coarse),
            )
        )
    return Reports(*(np.array(c) for c in zip(*rows, strict=True)))


def full(r):
    with np.errstate(divide="ignore"):
        return Data(flat(r.lat, r.lon), np.log(r.low), np.log(r.high))


def yes_no(r, line=np.log(3.0)):
    """The same stations, if they only told whether one can see 3 miles. Below that a pilot needs instruments."""
    clear = r.miles >= np.exp(line) - 1e-9
    return Data(
        flat(r.lat, r.lon),
        np.where(clear, line, -np.inf),
        np.where(clear, np.inf, line),
    )


# ---- the prior: a constant and a Matérn-3/2. p = (mean, log size, log reach in km, log sigma)
def kernel(p, a, b):
    a, b = a / jnp.exp(p[2]), b / jnp.exp(p[2])
    r = jnp.sqrt(
        3
        * jnp.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 1e-14)
    )
    return jnp.exp(2 * p[1]) * (1 + r) * jnp.exp(-r)


def prior(p, x):
    return kernel(p, x, x) + JITTER * jnp.eye(len(x))


# ---- one reading, seen through a cloud N(m, v) of possible fields. v = 0 is the likelihood itself
def blurred(low, high, m, v, sigma):
    """log ∫ p(y | f) N(f; m, v) df, and its first and second derivative in m, for p(y | f) = Φ((high − f) / σ) − Φ((low − f) / σ)."""
    t = jnp.sqrt(v + sigma**2)
    a, b = (jnp.maximum(low, -OPEN) - m) / t, (jnp.minimum(high, OPEN) - m) / t
    # Φ(b) − Φ(a), from the side where both are small
    turn = a + b > 0
    less, more = log_ndtr(jnp.where(turn, -b, a)), log_ndtr(jnp.where(turn, -a, b))
    whole = more + jnp.log1p(-jnp.exp(less - more))
    # the densities at the two limits, divided by Φ(b) − Φ(a)
    ea, eb = (jnp.exp(-0.5 * x**2 - LOG_ROOT - whole) for x in (a, b))
    g = (ea - eb) / t
    return whole, g, (a * ea - b * eb) / t**2 - g**2


def site(g, h, m, v):
    """The site (information, precision) that gives the cavity N(m, v) the mean m + v g and the variance v + v² h."""
    return (g - h * m) / (1 + v * h), -h / (1 + v * h)


def likelihood(data, f, p):
    return blurred(data.low, data.high, f, 0.0, jnp.exp(p[3]))


# ---- regression on sites whose precisions may be negative
def regression(L, mean, nat, lam):
    """Mean and covariance of q(f) ∝ N(f; mean, L Lᵀ) Π exp(nat f − ½ lam f²), and the logarithm of its integral.

    The matrix I + Lᵀ Λ L is positive definite exactly if q is a proper Gaussian, also with negative `lam`.
    """
    B = jnp.eye(len(lam)) + L.T @ (lam[:, None] * L)
    root = jnp.linalg.cholesky(B)
    half = solve_triangular(root, L.T, lower=True)
    S = half.T @ half
    r = nat - lam * mean
    up = S @ r
    integral = (
        0.5 * r @ up
        - jnp.log(jnp.diag(root)).sum()
        + (nat * mean - 0.5 * lam * mean**2).sum()
    )
    return mean + up, S, integral


def alone(m, v, nat, lam):
    """The same integral for one number: log ∫ N(f; m, v) exp(nat f − ½ lam f²) df."""
    r = nat - lam * m
    return (
        0.5 * v * r**2 / (1 + v * lam)
        - 0.5 * jnp.log1p(v * lam)
        + nat * m
        - 0.5 * lam * m**2
    )


def cavity(m, v, nat, lam):
    rest = 1 / v - lam
    return (m / v - nat) / rest, 1 / rest


def healthy(L, mean, nat, lam):
    """Whether the sites give a proper Gaussian, and every reading a cavity with a positive variance."""
    S = regression(L, mean, nat, lam)[1]
    v = jnp.diag(S)
    return jnp.isfinite(v).all() & (1 / v - lam > 0).all()


@partial(jax.jit, static_argnames=("most", "careful"))
def moments(
    L, p, data, rate=0.5, floor=-jnp.inf, most=500, tol=1e-9, start=None, careful=True
):
    """Expectation propagation, all sites at once. Returns nat, lam, m, S, the evidence, the rounds and the last move.

    If `careful`, a step is halved until all cavities are positive.
    """
    sigma = jnp.exp(p[3])
    n = len(data.low)

    def go(state):
        nat, lam, _, k = state
        m, S, _ = regression(L, p[0], nat, lam)
        mc, vc = cavity(m, jnp.diag(S), nat, lam)
        _, g, h = blurred(data.low, data.high, mc, vc, sigma)
        nat_new, lam_new = site(g, h, mc, vc)
        lam_new = jnp.maximum(lam_new, floor)
        step = lambda s: (nat + s * (nat_new - nat), lam + s * (lam_new - lam))
        if careful:
            size = jax.lax.while_loop(
                lambda s: ~healthy(L, p[0], *step(s)) & (s > 1e-4),
                lambda s: s / 2,
                rate,
            )
        else:
            size = rate
        return (
            *step(size),
            jnp.maximum(abs(nat_new - nat).max(), abs(lam_new - lam).max()),
            k + 1,
        )

    nat, lam = (jnp.zeros(n), jnp.zeros(n)) if start is None else start
    nat, lam, move, k = jax.lax.while_loop(
        lambda s: (s[2] > tol) & (s[3] < most), go, (nat, lam, jnp.inf, 0)
    )
    m, S, whole = regression(L, p[0], nat, lam)
    return (
        nat,
        lam,
        m,
        S,
        ep_evidence(m, jnp.diag(S), nat, lam, whole, p, data),
        k,
        move,
    )


@jax.jit
def sweep(m, S, nat, lam, p, data):
    """One round of EP with one site after the other. Each one changes the whole Gaussian, by a product of two vectors."""

    def one(state, n):
        m, S, nat, lam = state
        mc, vc = cavity(m[n], S[n, n], nat[n], lam[n])
        _, g, h = blurred(data.low[n], data.high[n], mc, vc, jnp.exp(p[3]))
        a, b = site(g, h, mc, vc)
        da, db = a - nat[n], b - lam[n]
        column, scale = S[n], 1 / (1 + db * S[n, n])
        return (
            m + scale * (da - db * m[n]) * column,
            S - scale * db * jnp.outer(column, column),
            nat.at[n].set(a),
            lam.at[n].set(b),
        ), jnp.maximum(abs(da), abs(db))

    state, moved = jax.lax.scan(one, (m, S, nat, lam), jnp.arange(len(nat)))
    return *state, moved.max()


def ep_evidence(m, v, nat, lam, whole, p, data):
    """log p(y) as EP sees it: the integral with all sites, and for each site what it leaves out."""
    mc, vc = cavity(m, v, nat, lam)
    z = blurred(data.low, data.high, mc, vc, jnp.exp(p[3]))[0]
    return whole + (z - alone(mc, vc, nat, lam)).sum()


# ---- Laplace: Newton with steps that are halved until they climb
@jax.jit
def top(L, p, data, most=200):
    """The mode, its covariance, Laplace's evidence, and the steps. In round coordinates, f = mean + L u."""
    log = lambda u: likelihood(data, p[0] + L @ u, p)[0].sum() - 0.5 * u @ u
    halves = 0.5 ** jnp.arange(30)

    def go(state):
        u, now, _, k = state
        f = p[0] + L @ u
        _, g, h = likelihood(data, f, p)
        lam = jnp.maximum(-h, 0.0)
        d = jnp.linalg.solve(jnp.eye(len(u)) + L.T @ (lam[:, None] * L), L.T @ g - u)
        tried = jax.vmap(lambda s: log(u + s * d))(halves)
        up = tried > now
        s = jnp.where(up.any(), halves[jnp.argmax(up)], 0.0)
        return (
            u + s * d,
            jnp.where(up.any(), tried[jnp.argmax(up)], now),
            abs(s * (L @ d)).max(),
            k + 1,
        )

    u = jnp.zeros(len(data.low))
    u, height, _, k = jax.lax.while_loop(
        lambda s: (s[2] > 1e-9) & (s[3] < most), go, (u, log(u), jnp.inf, 0)
    )
    f = p[0] + L @ u
    lam = -likelihood(data, f, p)[2]
    root = jnp.linalg.cholesky(jnp.eye(len(u)) + L.T @ (lam[:, None] * L))
    half = solve_triangular(root, L.T, lower=True)
    return f, half.T @ half, height - jnp.log(jnp.diag(root)).sum(), k, lam


# ---- the settings with the highest evidence, of EP or of Laplace
@jax.jit
@jax.value_and_grad
def down_ep(p, data, nat, lam):
    """−log p(y) of EP with the sites held still: at a fixed point the evidence doesn't notice when they move."""
    m, S, whole = regression(jnp.linalg.cholesky(prior(p, data.where)), p[0], nat, lam)
    return -ep_evidence(m, jnp.diag(S), nat, lam, whole, p, data)


@jax.jit
@jax.value_and_grad
def down_laplace(p, data, f):
    """−log p(y) of Laplace. The last Newton step carries the gradient of the mode in the settings."""
    f = jax.lax.stop_gradient(f)
    L = jnp.linalg.cholesky(prior(p, data.where))
    _, g, h = likelihood(data, f, p)
    f, _, _ = regression(L, p[0], g - h * f, -h)
    whole, g, h = likelihood(data, f, p)
    _, _, integral = regression(L, p[0], g - h * f, -h)
    return -(integral + (whole - (g - h * f) * f - 0.5 * h * f**2).sum())


BOX = [ends if i < 2 else tuple(np.log(ends)) for i, ends in enumerate(CONFIG["box"])]
START = np.array([*CONFIG["start"][:2], *np.log(CONFIG["start"][2:])])
found = jax.jit(
    lambda p, data, start: moments(
        jnp.linalg.cholesky(prior(p, data.where)), p, data, 0.7, start=start
    )
)
summit = jax.jit(
    lambda p, data: top(jnp.linalg.cholesky(prior(p, data.where)), p, data)
)


def climb(data, way="ep", start=START, steps=80, free=(0, 1, 2, 3)):
    """The settings with the highest evidence, and that evidence."""
    data, free, p = jax.tree.map(jnp.asarray, data), list(free), np.array(start, float)
    held = [(jnp.zeros(len(data.low)),) * 2]

    def score(q):
        p[free] = q
        if way == "ep":
            nat, lam, *_, move = found(jnp.asarray(p), data, held[0])
            value, slope = down_ep(jnp.asarray(p), data, nat, lam)
            if np.isfinite(value) and move < 1e-4:
                held[0] = nat, lam
        else:
            value, slope = down_laplace(
                jnp.asarray(p), data, summit(jnp.asarray(p), data)[0]
            )
        if not np.isfinite(value):
            return 1e3, np.zeros(len(free))
        return float(value) / len(data.low), np.asarray(slope)[free] / len(data.low)

    best = so.minimize(
        score,
        p[free],
        jac=True,
        method="L-BFGS-B",
        bounds=[BOX[i] for i in free],
        options=dict(maxiter=steps, ftol=1e-11),
    )
    p[free] = best.x
    return jnp.asarray(p), -float(best.fun) * len(data.low)


def named(p):
    return dict(
        zip(
            ("mean", "size", "km", "sigma"),
            [round(float(p[0]), 3), *np.exp(np.asarray(p)[1:]).round(4).tolist()],
            strict=True,
        )
    )


# ---- the exact answer
@partial(jax.jit, static_argnames=("keep", "thin", "warm"))
def exact(key, p, f, S, nat, lam, data, power=1.0, keep=4000, thin=10, warm=2000):
    """Draws of p(f | y): elliptical slice sampling (Murray et al., 2010) from EP's Gaussian N(f, S) instead of the prior.

    What is left for the slice is the likelihood divided by EP's sites, to the `power`. Also returns its logarithm.
    """
    n = len(f)
    root = jnp.linalg.cholesky(S + 1e-10 * jnp.eye(n))
    wrong = lambda v: (likelihood(data, v, p)[0] - nat * v + 0.5 * lam * v**2).sum()

    def move(state, key):
        d, now = state
        a, b, c = jax.random.split(key, 3)
        other, line, turn = (
            root @ jax.random.normal(a, (n,)),
            power * now + jnp.log(jax.random.uniform(b)),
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
            lambda s: ~(power * s[5] > line),
            shrink,
            (turn - 2 * jnp.pi, turn, turn, c, first, wrong(f + first)),
        )
        return (v, now), None

    def several(state, key):
        state, _ = jax.lax.scan(move, state, jax.random.split(key, thin))
        return state, (f + state[0], state[1])

    begin, onward = jax.random.split(key)
    state, _ = jax.lax.scan(
        move, (jnp.zeros(n), wrong(f)), jax.random.split(begin, warm)
    )
    return jax.lax.scan(several, state, jax.random.split(onward, keep))[1]


def true_evidence(key, p, data, rungs=6, keep=1500):
    """log p(y) without an approximation, and its error: from EP's Gaussian to the posterior in small steps."""
    L = jnp.linalg.cholesky(prior(p, data.where))
    nat, lam, m, S, *_ = moments(L, p, data)
    base = float(regression(L, p[0], nat, lam)[2])
    t = np.linspace(0, 1, rungs)
    said = [
        np.asarray(
            exact(
                jax.random.fold_in(key, k),
                p,
                m,
                S,
                nat,
                lam,
                data,
                power,
                keep,
                10,
                1000,
            )[1]
        )
        for k, power in enumerate(t)
    ]
    total, noise = base, 0.0
    for a, b, u, w in zip(t[:-1], t[1:], said[:-1], said[1:], strict=True):
        half = (b - a) / 2
        up, down = np.exp(half * (u - u.max())), np.exp(-half * (w - w.min()))
        total += (
            np.log(up.mean()) + half * u.max() - np.log(down.mean()) + half * w.min()
        )
        noise += up.var() / up.mean() ** 2 / effective_draws(
            up
        ) + down.var() / down.mean() ** 2 / effective_draws(down)
    return total, float(np.sqrt(noise))
