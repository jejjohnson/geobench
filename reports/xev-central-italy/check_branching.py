"""Checks of the numbers of tutorial 16.3 against pyrox-xtreme, and against a chain. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from posterior import CONFIG, exponential_law, filled, left_over, posterior, power_law
from pyrox_xtreme.point_processes.primitives.hawkes import exp_hawkes_log_prob
from quakes import DAYS, HERE, log_likelihood, quakes


times = quakes()
fit = json.loads((HERE / "fits/branching.json").read_text())

# the two fast likelihoods are the package's, and the one with all the pairs
record = filled(times, DAYS)
p = np.array([0.7, 0.75, 0.06])
theirs = exp_hawkes_log_prob(*record, p[0], p[1] / p[2], 1 / p[2])
print(exponential_law(*record, p), theirs)
assert abs(exponential_law(*record, p) - theirs) < 1e-6
left = left_over(record[0])
for p in ([0.1, 1.1, 0.002, 0.15], [0.3, 0.9, 0.01, 0.05], [0.2, 0.9, 0.05, 0.6]):
    pairs = log_likelihood("power", np.array(p), times, 0.0, DAYS)
    ours = power_law(*record, left, np.array(p))
    print(ours, pairs)
    assert abs(ours - pairs) < 0.01

# a chain says the same as the weighted draws
SEEN = 62.0
seen = jnp.array(times[times < SEEN])


def model():
    mu = numpyro.sample("mu", dist.LogNormal(np.log(0.5), 1.5))
    n = numpyro.sample("n", dist.Uniform(0, 1))
    w = numpyro.sample("w", dist.LogNormal(np.log(0.1), 1.5))
    every = jnp.ones(len(seen), bool)
    numpyro.factor("times", exp_hawkes_log_prob(seen, every, SEEN, mu, n / w, 1 / w))


chain = MCMC(NUTS(model), num_warmup=500, num_samples=2000, progress_bar=False)
chain.run(jax.random.key(0))
draws, _, worth = posterior(
    "exponential", "flat", times, SEEN, np.random.default_rng(1)
)
for name, ours in zip(("mu", "n", "w"), draws, strict=True):
    theirs = np.asarray(chain.get_samples()[name])
    levels = [0.05, 0.5, 0.95]
    a, b = np.quantile(theirs, levels), np.quantile(ours, levels)
    print(name, a.round(3), b.round(3))
    assert (abs(a - b) < 0.15 * theirs.std() + 0.02 * abs(b)).all()

# every posterior is worth enough draws, and well below 1 the ranges hold the truth as often as they say
worths = [r["worth"] for r in fit["priors"] + fit["magnitudes"]]
worths += [r["worth"] for rows in fit["days"].values() for r in rows]
print("the least effective draws", min(worths), "of", CONFIG["proposals"])
judged = json.loads((HERE / "fits/branching_judged.json").read_text())
for row in judged:
    print(row["children"], row["events"], row["posterior"], row["likely"])
    assert row["children"] > 0.9 or abs(row["posterior"]["inside"] - 0.9) < 0.05
print("all good")
