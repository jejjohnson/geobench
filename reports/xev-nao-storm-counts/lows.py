"""The lows that pass a place in winter, month by month, and a Poisson rate for them that follows covariates."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
EARTH = 6371.0  # km
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
MONTHS = CONFIG["months"]
WINTERS = CONFIG["winters"][1] - CONFIG["winters"][0] + 1


def fixes():
    """Every fix of a low: its track, time, place and pressure."""
    return pd.read_csv(HERE / "data/lows.csv", parse_dates=["time"])


def months():
    """The winter months of the record, one row each: its winter (the year of its January), its month, the indices, and the NAO of the month before."""
    table = pd.read_csv(HERE / "data/indices.csv")
    table.index = pd.PeriodIndex(table.month, freq="M")
    table["before"] = table.nao.shift(1)
    table["month"] = table.index.month
    table["winter"] = table.index.year + (table.month > 6)
    first, last = CONFIG["winters"]
    kept = table[table.month.isin(MONTHS) & table.winter.between(first, last)]
    # a month without tracks would count as one without lows
    ends = fixes().time.dt.to_period("M").agg(["min", "max"])
    if (
        kept.index[0] < ends["min"]
        or kept.index[-1] > ends["max"]
        or kept.isna().any(axis=None)
        or len(kept) != WINTERS * len(MONTHS)
    ):
        raise ValueError(
            "the data don't cover every month of the winters in the settings"
        )
    return kept


def passes(rows, place, near=CONFIG["near"]):
    """The fix at which each low is closest to a place, for the lows that come nearer than `near` km."""
    apart = on_globe(rows.lat, rows.lon, EARTH) - on_globe(*map(np.array, place), EARTH)
    # from the straight line through the Earth to the way along its surface
    away = 2 * EARTH * np.arcsin(np.linalg.norm(apart, axis=-1) / (2 * EARTH))
    there = rows.assign(away=away)[away < near]
    return there.loc[there.groupby("track").away.idxmin()].sort_values("time")


def by_month(events, table):
    """How many lows passed in each month of `table`."""
    found = events.time.dt.to_period("M").value_counts()
    return found.reindex(table.index, fill_value=0).to_numpy()


def columns(table, names):
    """The design matrix: a one for the month of the year, then the covariates."""
    kinds = [(table.month == m).to_numpy(float) for m in MONTHS]
    return np.column_stack([*kinds, *(table[n].to_numpy() for n in names)])


def log_prior(beta):
    p, k = CONFIG["prior"], len(MONTHS)
    return -0.5 * (
        (((beta[:k] - p["level"]) / p["reach"]) ** 2).sum()
        + ((beta[k:] / p["effect"]) ** 2).sum()
    )


def log_joint(beta, x, n):
    """The log-likelihood of the counts, Σ n log Λ − Λ with one Λ a month, plus the log-prior of the coefficients."""
    return (n * (x @ beta) - jnp.exp(x @ beta)).sum() + log_prior(beta)


@jax.jit
def fit_rate(x, n):
    """The most likely coefficients, by Newton's method, and the covariance of a normal law around them."""

    def loss(b):
        return -log_joint(b, x, n)

    def newton(beta, _):
        step = jnp.linalg.solve(jax.hessian(loss)(beta), jax.grad(loss)(beta))
        return beta - step / jnp.maximum(1.0, jnp.abs(step).max()), None

    k = len(MONTHS)
    start = jnp.zeros(x.shape[1]).at[:k].set(jnp.log(n.mean() + 0.1))
    beta, _ = jax.lax.scan(newton, start, None, length=CONFIG["steps"])
    return beta, jnp.linalg.inv(jax.hessian(loss)(beta))


def spread(n, expected, numbers):
    """The variance of the counts over what a Poisson law gives them. 1 if the law is right."""
    return ((n - expected) ** 2 / expected).sum(-1) / (n.shape[-1] - numbers)
