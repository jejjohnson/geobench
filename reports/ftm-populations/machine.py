"""The flights, and one likelihood for the leaks under them: when they come, how big they
are, whether the camera sees them, and how it misreads them.

The leaks have z = ln(rate) ~ N(μ, σ²). A leak is seen in wind u with the chance
p(z, u) = c Φ((z − h − γ ln(u / u₀)) / b), and its reading is x ~ N(z, s²). All of these are
normal, so the size of the leak can be summed over by hand.
"""

import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jax.scipy.special import log_ndtr, ndtr
from jax.scipy.stats import norm
from looks import CONFIG as LOOKS, kept_plumes
from plumes import windy_flights
from scipy.special import expit
from scipy.stats import norm as normal

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
REFERENCE = LOOKS["reference_wind"]
RANGE = [(1 - CONFIG["level"]) / 2, 0.5, (1 + CONFIG["level"]) / 2]
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(CONFIG["nodes"])
WEIGHTS = WEIGHTS / WEIGHTS.sum()


class Record(NamedTuple):
    """The plumes and the strips of some flights."""

    logs: np.ndarray  # ln(reading / (kg/h)) of each plume, nan where it has none
    strip: np.ndarray  # in which the plume lies
    wind: np.ndarray  # of each strip, ln(wind / reference)
    hours: np.ndarray  # of each strip
    flight: np.ndarray  # of each strip

    def only(self, keep):
        """The same for some of the strips."""
        place = np.cumsum(keep) - 1
        mine = keep[self.strip]
        return Record(
            self.logs[mine],
            place[self.strip[mine]],
            self.wind[keep],
            self.hours[keep],
            self.flight[keep],
        )


def flights():
    """Spring 2024, with the plumes that have no rate too."""
    plumes = kept_plumes()
    name = plumes.strip.str[:18]
    _, strips = windy_flights()
    place = {n: i for i, n in enumerate(strips.strip)}
    wind = plumes.groupby(name).wind_speed_avg_auto.median()
    return Record(
        np.log(plumes.emission_auto.to_numpy(float)),
        name.map(place).to_numpy(int),
        np.log(wind[strips.strip].to_numpy() / REFERENCE),
        strips.hours.to_numpy(),
        strips.flight_id.to_numpy(),
    )


def laser():
    """What the laser survey found in the same basin: kg/h, the largest first."""
    return np.loadtxt(HERE / f"data/laser_{CONFIG['laser']}.csv", skiprows=1)


def between(values):
    """The low end, the middle and the high end of a range, over the first axis."""
    return np.quantile(values, RANGE, axis=0).T


def log_prior(q, priors):
    """Of some unknowns, each with a normal prior: a mean and a width."""
    return sum(norm.logpdf(q[k], *v) for k, v in priors.items())


def line(eye, wind):
    """ln(rate) that is seen half of the time, but for the ceiling."""
    return eye["half"] + eye["power"] * wind


def chance(eye, z, wind):
    """p(z, u): the chance that a leak is seen."""
    far = (z - line(eye, wind)) / jnp.exp(eye["blur"])
    return jax.nn.sigmoid(eye["ceiling"]) * ndtr(far)


def log_share(eye, mu, sigma, wind):
    """ln p̄(u)."""
    far = (mu - line(eye, wind)) / jnp.hypot(jnp.exp(eye["blur"]), sigma)
    return jax.nn.log_sigmoid(eye["ceiling"]) + log_ndtr(far)


def share(eye, mu, sigma, wind):
    """p̄(u): the share of all leaks that is seen in this wind."""
    return jnp.exp(log_share(eye, mu, sigma, wind))


def log_read(eye, mu, sigma, x, wind):
    """ln of the density of a reading x and of being seen: ∫ f(z) p(z, u) N(x; z, s²) dz."""
    s = jnp.exp(eye["misread"])
    wide = jnp.hypot(sigma, s)
    pull = (sigma / wide) ** 2
    likely = mu + pull * (x - mu)  # the leak behind this reading, and how unsure it is
    unsure = pull * s**2
    far = (likely - line(eye, wind)) / jnp.sqrt(jnp.exp(eye["blur"]) ** 2 + unsure)
    return norm.logpdf(x, mu, wide) + jax.nn.log_sigmoid(eye["ceiling"]) + log_ndtr(far)


def machine(eye, misread=True, hides=True):
    """The eye without one of its faults: it reads every leak right, or sees every leak."""
    eye = dict(eye)
    if not misread:
        eye["misread"] = jnp.full_like(eye["misread"], -12.0)
    if not hides:
        eye["half"] = jnp.full_like(eye["half"], -1e3)
        eye["ceiling"] = jnp.full_like(eye["ceiling"], 30.0)
    return eye


def log_law(q, eye, record):
    """ln of the one likelihood, with the pace λ summed over (a flat prior on ln λ), and the
    priors of the law."""
    mu, sigma = q["mu"], jnp.exp(q["spread"])
    wind = record.wind[record.strip]
    rated = jnp.isfinite(record.logs)
    x = jnp.nan_to_num(record.logs)
    seen = jnp.where(
        rated,
        log_read(eye, mu, sigma, x, wind),
        jnp.log(share(eye, mu, sigma, wind)),
    )
    looked = (share(eye, mu, sigma, record.wind) * record.hours).sum()
    return seen.sum() - len(record.logs) * jnp.log(looked) + log_prior(q, CONFIG["law"])


def newton(loss, x0):
    """The unknowns with the smallest loss, by Newton's steps that never go up."""
    how = CONFIG["newton"]

    def step(x, _):
        size, turn = jnp.linalg.eigh(jax.hessian(loss)(x))
        safe = jnp.maximum(jnp.abs(size), how["ridge"])
        move = turn @ ((turn.T @ jax.grad(loss)(x)) / safe)
        sizes = 0.5 ** jnp.arange(how["halvings"])
        tried = jax.vmap(lambda a: loss(x - a * move))(sizes)
        best = jnp.nanargmin(tried)
        return jnp.where(tried[best] < loss(x), x - sizes[best] * move, x), None

    return jax.lax.scan(step, x0, None, length=how["steps"])[0]


def laws(eyes, record, key):
    """A draw of the law and of the pace for each draw of the eye: the best fit, and a normal
    law round it."""
    x0, by_name = ravel_pytree({k: float(v[0]) for k, v in CONFIG["law"].items()})
    record = Record(*(jnp.asarray(v) for v in record))

    @jax.jit
    def one(eye, key):
        def loss(x):
            return -log_law(by_name(x), eye, record)

        x = newton(loss, x0)
        root = jnp.linalg.cholesky(jnp.linalg.inv(jax.hessian(loss)(x)))
        k1, k2 = jax.random.split(key)
        q = by_name(x + root @ jax.random.normal(k1, x.shape))
        seen = share(eye, q["mu"], jnp.exp(q["spread"]), record.wind) * record.hours
        pace = jax.random.gamma(k2, len(record.logs)) / seen.sum()
        return dict(q, pace=pace, best=-loss(x))

    keys = jax.random.split(key, len(eyes["half"]))
    out = jax.lax.map(lambda a: one(*a), (eyes, keys), batch_size=CONFIG["batch"])
    return {k: np.asarray(v) for k, v in out.items()}


def eyes(without=None):
    """The draws of the eye that `fit_eye.py` saved. `without` names what the eye hasn't seen:
    `windy` strips, or a flight."""
    saved = json.loads((HERE / "fits/eye.json").read_text())
    draws = saved["draws"] if without is None else saved["without"][str(without)]
    return {k: jnp.asarray(v) for k, v in draws.items()}


def campaign(law, eye, j, record, rng, own=1.0):
    """One made campaign over the strips of `record`, from draw `j` of the law and the eye:
    ln(size) of all leaks, which of them are seen, and their readings. `own` is the pace of
    each strip as a share of the pace of the law."""
    mine = {k: float(v[j]) for k, v in eye.items()}
    leaks = rng.poisson(law["pace"][j] * record.hours * own)
    z = rng.normal(law["mu"][j], np.exp(law["spread"][j]), leaks.sum())
    far = (z - line(mine, np.repeat(record.wind, leaks))) / np.exp(mine["blur"])
    seen = rng.random(len(z)) < expit(mine["ceiling"]) * normal.cdf(far)
    return z, seen, z[seen] + np.exp(mine["misread"]) * rng.normal(size=seen.sum())


def save(name, values):
    """Write `fits/<name>.json`."""
    plainly = lambda x: np.asarray(x).tolist()
    text = json.dumps(values, indent=1, allow_nan=False, default=plainly)
    (HERE / f"fits/{name}.json").write_text(text)
