"""The chance of a clear sky over Costa Rica from the few looks of Sentinel-2, as a GP on yes or no, and variational inference for it.

`f` is what decides whether a look is clear: `f = mean + map(place) + weather(place, day)`, and a look is clear with the
chance Φ(f). The parts of the inference that tutorial 11.4 has already, which are expectation propagation, Laplace and
the exact sampler, come from `../gp-smoke-day/model.py`: there a yes is a report without an upper limit.
"""

import importlib.util
import sys
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.special import log_ndtr

from geobench.tutorials.runs import effective_draws
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent


def borrowed(name, folder="gp-smoke-day"):
    """A script of another report, as a module."""
    spec = importlib.util.spec_from_file_location(
        f"smoke_{name}", HERE.parent / folder / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


smoke = borrowed("model")
regression, alone, cavity = smoke.regression, smoke.alone, smoke.cavity
SEED = CONFIG["seed"]
JITTER = CONFIG["jitter"]  # on the diagonal of the prior, a constant
CENTRE = CONFIG["centre"]
STEP = CONFIG["step"]  # degrees between the places
MONTH = range(CONFIG["month"])  # January
NODES, WEIGHTS = (jnp.asarray(c) for c in np.polynomial.hermite_e.hermegauss(40))
WEIGHTS = WEIGHTS / WEIGHTS.sum()


class Sky(NamedTuple):
    km: np.ndarray  # (C, 2) of all pixels on land, km east and km north
    lat: np.ndarray
    lon: np.ndarray
    clear: (
        np.ndarray
    )  # (91, 3, C): at 16:00, 16:10 and 16:20 UTC, nan if GOES was silent
    whole: (
        np.ndarray
    )  # (91, C): 1 if the square of 10 km around the pixel was clear at 16:10
    passes: np.ndarray  # (P, 2): day and which of the three times
    looks: np.ndarray  # (P, C): whether Sentinel-2 saw the pixel
    grid: np.ndarray  # (C, 2): row and column in the image


class Looks(NamedTuple):
    where: np.ndarray  # (N, 2), km
    day: np.ndarray  # (N,)
    y: np.ndarray  # (N,): 1 clear, -1 cloudy
    place: np.ndarray  # (N,): number of the place


def flat(lat, lon):
    return np.stack(
        [
            (np.asarray(lon, float) - CENTRE[1]) * 111.2 * np.cos(np.radians(10)),
            (np.asarray(lat, float) - CENTRE[0]) * 111.2,
        ],
        -1,
    )


def sky():
    with np.load(HERE / "data/sky.npz") as z:
        n = len(z["lat"])
        bits = lambda k: np.unpackbits(z[k], axis=-1, count=n)
        silent = ~z["known"]
        clear, whole = bits("clear").astype(float), bits("whole").astype(float)
        clear[silent], whole[silent[:, 1]] = np.nan, np.nan
        return Sky(
            flat(z["lat"], z["lon"]),
            z["lat"],
            z["lon"],
            clear,
            whole,
            z["passes"],
            bits("looks").astype(bool),
            np.column_stack([z["row"], z["column"]]),
        )


def places(s, step=STEP):
    """The pixels nearest to a regular grid, on land."""
    km = flat(
        *(
            c.ravel()
            for c in np.meshgrid(
                np.arange(8 + step / 2, 11.4, step),
                np.arange(-86 + step / 2, -82, step),
                indexing="ij",
            )
        )
    )
    far = ((km[:, None] - s.km[None]) ** 2).sum(2)
    return far.argmin(1)[np.sqrt(far.min(1)) < 2.0]


def looks(s, at, days=MONTH):
    """What Sentinel-2 saw at the pixels `at`. A pass without a cloud mask is left out."""
    rows = [
        (at[k], d, 2 * s.clear[d, t, at[k]] - 1, k)
        for (d, t), seen in zip(s.passes, s.looks, strict=True)
        if d in days and np.isfinite(s.clear[d, t, 0])
        for k in np.flatnonzero(seen[at])
    ]
    pixel, day, y, place = (np.array(c) for c in zip(*rows, strict=True))
    return Looks(s.km[pixel], day.astype(float), y, place)


# ---- the prior: p = (mean, log size and log km of the map, log size and log km of the weather)
def matern(size, km, a, b):
    r = jnp.sqrt(
        3 * jnp.maximum(((a[:, None] - b[None]) ** 2).sum(2), 1e-14)
    ) / jnp.exp(km)
    return jnp.exp(2 * size) * (1 + r) * jnp.exp(-r)


def lasting(p, a, b):
    """The map: the same on all days."""
    return matern(p[1], p[2], a, b)


def prior(p, x, day):
    """The map plus the weather, which knows nothing of the other days."""
    return (
        lasting(p, x, x)
        + (day[:, None] == day[None]) * matern(p[3], p[4], x, x)
        + JITTER * jnp.eye(len(x))
    )


# ---- one yes or no: log Φ(y f) and its slope and bend, at one point, and their averages over N(m, v)
def look(y, f):
    a = y * f
    value = log_ndtr(a)
    r = jnp.exp(-0.5 * a**2 - 0.5 * jnp.log(2 * jnp.pi) - value)
    return value, y * r, -r * (a + r)


def average(y, m, v):
    f = m[:, None] + jnp.sqrt(v)[:, None] * NODES
    return tuple(part @ WEIGHTS for part in look(y[:, None], f))


def bound(m, v, nat, lam, whole, y):
    """The bound on log p(y): the integral with all sites, plus the average of what each site leaves out."""
    return whole + (average(y, m, v)[0] - (nat * m - 0.5 * lam * (m**2 + v))).sum()


@partial(jax.jit, static_argnames="most")
def climb_sites(L, mean, y, rate=0.7, most=500, tol=1e-9, start=None):
    """Variational inference with natural-gradient steps. Returns nat, lam, m, S, the bound, the rounds and the last move."""
    n = len(y)

    def go(state):
        nat, lam, _, k = state
        m, S, _ = regression(L, mean, nat, lam)
        _, g, h = average(y, m, jnp.diag(S))
        new, bend = g - h * m, -h
        return (
            nat + rate * (new - nat),
            lam + rate * (bend - lam),
            jnp.maximum(abs(new - nat).max(), abs(bend - lam).max()),
            k + 1,
        )

    nat, lam = (jnp.zeros(n), jnp.zeros(n)) if start is None else start
    nat, lam, move, k = jax.lax.while_loop(
        lambda s: (s[2] > tol) & (s[3] < most), go, (nat, lam, jnp.inf, 0)
    )
    m, S, whole = regression(L, mean, nat, lam)
    return nat, lam, m, S, bound(m, jnp.diag(S), nat, lam, whole, y), k, move


# ---- the other two, from 11.4: a yes is an interval from 0 up, and the noise is 1
def as_report(p, y):
    zero = jnp.zeros(len(y))
    return jnp.array([p[0], 0.0, 0.0, 0.0]), smoke.Data(
        zero, jnp.where(y > 0, 0.0, -jnp.inf), jnp.where(y > 0, jnp.inf, 0.0)
    )


def solve(way, L, p, y, start=None):
    """The Gaussian of one method at the looks: m, S, its number for log p(y), nat, lam, and whether it settled."""
    q, data = as_report(p, y)
    if way == "vi":
        nat, lam, m, S, value, _, move = climb_sites(L, p[0], y, start=start)
    elif way == "ep":
        nat, lam, m, S, value, _, move = smoke.moments(
            L, q, data, CONFIG["damping"], tol=1e-9, start=start, careful=False
        )
    else:
        m, S, value, _, lam = smoke.top(L, q, data)
        nat, move = look(y, m)[1] + lam * m, 0.0
    return m, S, value, nat, lam, move


# ---- the settings with the highest number, for each method
def minus(way, K, p, y, m, nat, lam):
    """−log p(y) of a method. For the bound and for EP the sites are held still, for Laplace the last step carries the slope."""
    L = jnp.linalg.cholesky(K)
    if way == "laplace":
        m = jax.lax.stop_gradient(m)
        _, g, h = look(y, m)
        m = regression(L, p[0], g - h * m, -h)[0]
        value, g, h = look(y, m)
        return -(
            regression(L, p[0], g - h * m, -h)[2]
            + (value - (g - h * m) * m - 0.5 * h * m**2).sum()
        )
    m, S, whole = regression(L, p[0], nat, lam)
    if way == "vi":
        return -bound(m, jnp.diag(S), nat, lam, whole, y)
    q, data = as_report(p, y)
    return -smoke.ep_evidence(m, jnp.diag(S), nat, lam, whole, q, data)


BOX = [
    ends if i in (0, 1, 3) else tuple(np.log(ends))
    for i, ends in enumerate(CONFIG["box"])
]
START = np.array(
    [v if i in (0, 1, 3) else np.log(v) for i, v in enumerate(CONFIG["start"])]
)


def best(way, y, prior_of, start=START, free=(0, 1, 2, 3, 4), steps=80):
    """The settings with the highest number for log p(y), and that number. `prior_of(p)` is the covariance at the looks."""
    y, free, p, n = jnp.asarray(y), list(free), np.array(start, float), len(y)
    held = [None]
    fit = jax.jit(
        lambda p, start: solve(way, jnp.linalg.cholesky(prior_of(p)), p, y, start)
    )
    slope = jax.jit(
        jax.value_and_grad(
            lambda p, m, nat, lam: minus(way, prior_of(p), p, y, m, nat, lam)
        )
    )

    def score(q):
        p[free] = q
        zero = (jnp.zeros(n), jnp.zeros(n))
        m, _, _, nat, lam, move = fit(jnp.asarray(p), held[0] or zero)
        if not move < 1e-5 and held[0]:
            m, _, _, nat, lam, move = fit(jnp.asarray(p), zero)
        value, up = slope(jnp.asarray(p), m, nat, lam)
        if not np.isfinite(value) or not move < 1e-3:
            return 1e3, np.zeros(len(free))
        held[0] = nat, lam
        return float(value) / n, np.asarray(up)[free] / n

    found = so.minimize(
        score,
        p[free],
        jac=True,
        method="L-BFGS-B",
        bounds=[BOX[i] for i in free],
        options=dict(maxiter=steps, ftol=1e-11),
    )
    p[free] = found.x
    return jnp.asarray(p), -float(found.fun) * n


def named(p):
    return dict(
        zip(
            ("mean", "size", "km", "weather", "weather_km"),
            [round(float(p[0]), 3), *np.exp(np.asarray(p)[1:]).round(3).tolist()],
            strict=False,
        )
    )


# ---- the exact answer
def exact(
    key,
    L,
    p,
    y,
    power=1.0,
    keep=CONFIG["keep"],
    thin=CONFIG["thin"],
    warm=CONFIG["warm"],
):
    """Draws of p(f | y) with the sampler of 11.4, which starts from EP's Gaussian."""
    q, data = as_report(p, y)
    m, S, _, nat, lam, _ = solve("ep", L, p, y)
    return smoke.exact(key, q, m, S, nat, lam, data, power, keep, thin, warm)


def true_evidence(key, L, p, y, rungs=CONFIG["rungs"], keep=CONFIG["rung_keep"]):
    """log p(y) without an approximation, and its error: from EP's Gaussian to the posterior in small steps, as in 11.4."""
    _, _, _, nat, lam, _ = solve("ep", L, p, y)
    base, t = float(regression(L, p[0], nat, lam)[2]), np.linspace(0, 1, rungs)
    said = [
        np.asarray(exact(jax.random.fold_in(key, k), L, p, y, power, keep, 10, 1000)[1])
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
