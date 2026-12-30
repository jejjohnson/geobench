"""Checks of tutorial 18.3's mean wait: against pyrox-xtreme's integral, against waits in made records, its differential equation, and its average over the storms. Run by hand, half a minute."""

import json

import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.primitives import ipp_mean_residual_life
from season import CONFIG as SEASON, waves
from waiting import (
    DAYS,
    EDGES,
    HERE,
    make,
    mean_wait,
    place_of,
    rate_of,
    real_waits,
    wait_quantile,
)


fit = json.loads((HERE / "fits/waiting.json").read_text())
beta = jnp.asarray(fit["beta"])
rate = rate_of(beta)
wait = mean_wait(rate) * DAYS

starts = jnp.array([0.0, 0.25, 0.5, 0.67, 0.8])
log_rate = lambda t: waves(t, SEASON["waves"]) @ beta
theirs = DAYS * ipp_mean_residual_life(starts, log_rate)
print("ours", wait[place_of(starts)], "pyrox", theirs)
assert np.allclose(wait[place_of(starts)], theirs, rtol=2e-3)

# m' = λ m - 1, with the steps in years
slope = np.diff(np.append(wait, wait[0])) / DAYS * len(wait)
middle = (wait + np.roll(wait, -1)) / 2 / DAYS
assert np.abs(slope - (rate * middle - 1)).max() < 1e-3

# just after a storm, the mean wait is one over the usual rate
assert np.isclose((middle * rate).sum() / rate.sum(), 1 / rate.mean(), rtol=1e-5)

# made records: the mean and the quantiles of the waits from 1 September
rng = np.random.default_rng(0)
years = 100_000
start = EDGES[place_of(243 / 365)]
found = real_waits(make(rate, years, rng), start, years)
print("made", found.mean() * DAYS, np.quantile(found, [0.05, 0.5, 0.95]) * DAYS)
place = place_of(start)
assert abs(found.mean() * DAYS / wait[place] - 1) < 0.02
said = [wait_quantile(rate, q)[place] * DAYS for q in (0.05, 0.5, 0.95)]
print("said", wait[place], said)
assert np.allclose(np.quantile(found, [0.05, 0.5, 0.95]) * DAYS, said, rtol=0.03)
print("all good")
