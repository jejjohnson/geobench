"""Checks of the numbers of tutorial 16.1 against pyrox-xtreme and against theory. Run by hand."""

import json

import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.operators import (
    ExponentialHawkes,
    ExponentialKernel,
    GeneralHawkesProcess,
)
from quakes import DAYS, HERE, SEEN, log_likelihood, make, quakes


fit = json.loads((HERE / "fits/hawkes.json").read_text())
times = quakes()
base, children, delay = p = fit["models"]["exponential"]["whole"]
mask = jnp.ones(len(times), bool)

# the likelihood of the whole record, with the package's two processes
ours = float(log_likelihood("exponential", jnp.array(p), times, 0.0, DAYS))
fast = ExponentialHawkes(base, children / delay, 1 / delay, DAYS)
kernel = ExponentialKernel(jnp.array(children / delay), jnp.array(1 / delay))
pairs = GeneralHawkesProcess(base, kernel, DAYS)
print(ours, *(float(law.log_prob(times, mask)) for law in (fast, pairs)))
assert all(abs(float(law.log_prob(times, mask)) - ours) < 1e-6 for law in (fast, pairs))

# the days that are hidden are the whole minus the days before
parts = sum(
    float(log_likelihood("exponential", jnp.array(p), times, *w))
    for w in ((0.0, SEEN), (SEEN, DAYS))
)
assert abs(parts - ours) < 1e-6

# the chance of a quiet hour, by formula and by making the next hour many times
rng, now = np.random.default_rng(0), float(times[600]) + 0.01
past = times[times < now]
copy, _ = make("exponential", p, now, now + 1 / 24, 20000, rng, past)
gap = now - past
wait = (
    base / 24
    + children * (np.exp(-gap / delay) - np.exp(-(gap + 1 / 24) / delay)).sum()
)
quiet = 1 - len(np.unique(copy)) / 20000
print("quiet hour", quiet, np.exp(-wait))
assert abs(quiet - np.exp(-wait)) < 0.015

# long made records have the mean μ / (1 − n), and a variance that is 1 / (1 − n)² of the mean
copy, time = make("exponential", p, 0.0, 400.0, 4000, rng)
n = np.bincount(copy[time > 100], minlength=4000)
print(
    "mean",
    n.mean() / 300,
    base / (1 - children),
    "spread",
    n.var() / n.mean(),
    (1 - children) ** -2,
)
assert abs(n.mean() / 300 * (1 - children) / base - 1) < 0.02
assert abs(n.var() / n.mean() * (1 - children) ** 2 - 1) < 0.1
print("all good")
