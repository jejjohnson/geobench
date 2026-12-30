"""The hum of the ground on Santa Barbara Island as a Markov GP, read off a few states in time."""

import os
from multiprocessing import current_process
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.special import gammaln
from pyrox.likelihoods import GaussianLikelihood, Likelihood
from pyrox_ssm import InducingStatesPrior, MaternSDE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
MINUTES = CONFIG["minutes"]  # readings a day
WINTER = CONFIG["winter"]  # days, the piece that is short enough for every rival
WIDE = CONFIG[
    "wide"
]  # an earthquake's reading can lie anywhere in this range of the logarithm


def one_core():
    """Keep this process on one core. With more, XLA's threads on a CPU sometimes wait for each other for ever."""
    cores = sorted(os.sched_getaffinity(0))
    number = current_process()._identity  # () in the main process, (k,) in worker k
    os.sched_setaffinity(0, {cores[(number[0] if number else 0) % len(cores)]})


def read_hum():
    """Time (days), the logarithm of the power from its median, and which minutes have one."""
    with np.load(HERE / "data/hum.npz") as saved:
        power = saved["power"].astype(float)
    seen = np.isfinite(power)
    y = np.log(np.where(seen, power, 1.0))
    return (
        np.arange(len(y)) / MINUTES,
        np.where(seen, y - np.median(y[seen]), 0.0),
        seen,
    )


def read_waves():
    return pd.read_csv(HERE / "data/waves.csv", index_col="time", parse_dates=True)


def hourly_median(y, seen):
    """The median of the readings of each hour, NaN if it has none."""
    hours = np.where(seen, y, np.nan).reshape(-1, 60)
    heard, middle = np.isfinite(hours).any(1), np.full(len(hours), np.nan)
    middle[heard] = np.nanmedian(hours[heard], axis=1)
    return middle


def calm(y, seen):
    """The minutes without an earthquake: within 3 (a factor of 20 in power) of the median of their hour."""
    middle = np.nan_to_num(np.repeat(hourly_median(y, seen), 60))
    return seen & (np.abs(y - middle) < 3)


def states(days, a_day):
    """Inducing times, `a_day` of them in a day."""
    return jnp.linspace(0.0, days, round(days * a_day) + 1)


class Hum(Likelihood):
    """The power of one minute: a Gamma with mean exp(f) and `nu` degrees, or an earthquake with chance `quake`."""

    nu: jax.Array
    quake: jax.Array

    def log_prob(self, f, y, X=None):
        r = y - f
        hum = self.nu * jnp.log(self.nu) - gammaln(self.nu) + self.nu * (r - jnp.exp(r))
        return jnp.sum(
            jnp.logaddexp(jnp.log1p(-self.quake) + hum, jnp.log(self.quake / WIDE))
        )


def summary(theta, Z, times, y, seen, order=1):
    """The record in the states at `Z`; `theta` holds the logarithms of variance, memory, nu, quake."""
    kernel = MaternSDE(jnp.exp(theta[0]), jnp.exp(theta[1]), order=order)
    return InducingStatesPrior(kernel, Z).condition(
        Hum(jnp.exp(theta[2]), jnp.exp(theta[3])), times, y, mask=seen
    )


def plain(theta, Z, times, y, seen, order=1):
    """The same with Gaussian noise; `theta` holds log variance, log memory, log noise sd, mean."""
    kernel = MaternSDE(jnp.exp(theta[0]), jnp.exp(theta[1]), order=order)
    prior = InducingStatesPrior(kernel, Z, mean_fn=lambda t: jnp.full_like(t, theta[3]))
    return prior.condition(
        GaussianLikelihood(jnp.exp(2 * theta[2])), times, y, mask=seen
    )


bound = eqx.filter_jit(
    lambda theta, Z, times, y, seen, order: (
        summary(theta, Z, times, y, seen, order).bound
    )
)
