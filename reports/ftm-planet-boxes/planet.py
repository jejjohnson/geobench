"""The planet as one box or two: what the air holds, moved on year by year, and the fit of
what goes in and out. Every page of the chapter uses it."""

import json
from pathlib import Path

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pandas as pd
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
HERE = Path(__file__).resolve().parent
TG = CONFIG["tg_per_ppb"]  # Tg of methane in the whole air for one ppb
TAU = CONFIG["lifetime"]["middle"]  # years
MONTHS = (jnp.arange(12) + 0.5) / 12


def record():
    """The planet's records, a row a year."""
    return pd.read_csv(HERE / "data/planet.csv", index_col="year")


def march(rates, start, controls):
    """Solve dy/dt = rates(y, control) year by year, each with its own control.

    Gives the mean of y over each year, and y at the end of each."""
    term = dfx.ODETerm(lambda t, y, control: rates(y, control))
    save = dfx.SaveAt(subs=[dfx.SubSaveAt(ts=MONTHS), dfx.SubSaveAt(t1=True)])

    def year(y, control):
        out = dfx.diffeqsolve(
            term,
            dfx.Tsit5(),
            0.0,
            1.0,
            1 / CONFIG["steps"],
            y,
            control,
            saveat=save,
            adjoint=dfx.ForwardMode(),  # the slopes are taken forwards, in `settle`
        ).ys
        end = jax.tree.map(lambda v: v[0], out[1])
        return end, (jax.tree.map(lambda v: v.mean(0), out[0]), end)

    return jax.lax.scan(year, start, controls)[1]


def settle(misfit, guess):
    """The best x and its covariance, for a `misfit` whose entries are all in units of
    their own error, and the singular values of its slope: the log
    evidence (Laplace) is minus half the squared misfit less the sum of their logarithms."""
    rule = CONFIG["solver"]
    solver = optx.LevenbergMarquardt(rtol=rule["rtol"], atol=rule["atol"])
    best = optx.least_squares(
        lambda x, _: misfit(x), solver, guess, max_steps=rule["max_steps"]
    ).value
    slope = jax.jacfwd(misfit)(best)
    _, s, vt = jnp.linalg.svd(slope, full_matrices=False)
    return best, (vt.T / s**2) @ vt, s


def draws(best, cov, count, seed):
    """Draws from the fit."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(
        np.asarray(best), np.asarray(cov), count, method="eigh"
    )


def span(values, axis=0):
    """The middle and the range of nine in ten."""
    low, mid, high = np.quantile(values, [0.05, 0.5, 0.95], axis)
    return dict(mid=mid, low=low, high=high)


def save(name, numbers):
    """Write `fits/<name>.json`."""
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(numbers, default=plain))
